module Glam_multi_source_sssp

using Finch

const GLAM_ARG_NAMES = ("G", "S", )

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

# The extent of axis `axis` of A, 0-based, as an Int64 scalar with fill 0.
function glam_size(A, axis)
    return Finch.Tensor(Finch.ElementLevel(0, Int64[size(A)[ndims(A) - axis]]))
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

# Ranges the GLAM backend builds outside of Finch kernels.

# The Dense Int64 vector 0, 1, ..., n - 1 with fill 0, where n is a scalar:
# entry i holds its own 0-based index.
function glam_arange(n)
    n = Int(n[])
    return Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, collect(0:(n - 1))), n))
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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#17898 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17897 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17898_nnz_count#17911 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_prev#17897, #active#17898, D, D_new, G, ##active#17898_nnz_count#17911
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Scalar{0, Int64}(0)
        v7 = 1
        v8 = 1
    Finch.@finch_kernel function kernel_8274aec0feae4da3a8cd106a4962b49d_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v3 .= Inf
        for v19 = 1:v7
            for v20 = 1:v8
                v3[v20,v19] <<Finch.initwrite(Inf)>>= ifelse(v0[v20,v19],0.0,Inf)
            end
        end
        v4 .= Inf
        v6 .= 0
        v5 .= Inf
        for v21 = 1:v7
            for v22 = 1:v8
                let v23 = v3[v22,v21]
                    v4[v22,v21] <<Finch.initwrite(Inf)>>= v23
                    v6[] += !isequal(v23,Inf)
                    v5[v22,v21] <<Finch.initwrite(Inf)>>= v23
                end
            end
        end
        return v5,v4,v3,v1,v2,v6
    end
end)

function kernel_8274aec0feae4da3a8cd106a4962b49d(v0, v1, v2, v3, v4, v5, v6, v7, v8)
    glam_s_v6 = Finch.Scalar{0, Int64}(glam_scalar_value(v6))
    glam_results = kernel_8274aec0feae4da3a8cd106a4962b49d_scalars(v0, v1, v2, v3, v4, v5, glam_s_v6, v7, v8)
    glam_scalar_store!(v6, glam_s_v6)
    return map(x -> x === glam_s_v6 ? v6 : x, glam_results)
end

# block kernel 1
# arguments: #D_new_new#17899 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17897 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#17898 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#17900 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_new_new#17899, #D_prev#17897, #active#17898, #changed#17900, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_38fe92ecf5df4159909d8e075c4f2ea8_scalars(v0,v1,v2,v3,v4,v5)
        v5[] := true
        return v0,v1,v2,v5,v3,v4
    end
end)

function kernel_38fe92ecf5df4159909d8e075c4f2ea8(v0, v1, v2, v3, v4, v5)
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_results = kernel_38fe92ecf5df4159909d8e075c4f2ea8_scalars(v0, v1, v2, v3, v4, glam_s_v5)
    glam_scalar_store!(v5, glam_s_v5)
    return map(x -> x === glam_s_v5 ? v5 : x, glam_results)
end

# block kernel 2
# arguments: ##active#17898_alt#17907 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#17899 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17897 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#17898 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #changed#17900 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#17898_in_dense#17910 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#17898_alt#17907, ##active#17898_in_dense#17910, #D_new_new#17899, #D_prev#17897, #active#17898, #changed#17900, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_215d9c19a01e412bb49942f02969c626_scalars(v0,v1,v2,v3,v4,v5,v6,v7)
        v7[] := true
        return v0,v7,v1,v2,v3,v4,v5,v6
    end
end)

function kernel_215d9c19a01e412bb49942f02969c626(v0, v1, v2, v3, v4, v5, v6, v7)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_results = kernel_215d9c19a01e412bb49942f02969c626_scalars(v0, v1, v2, v3, glam_s_v4, v5, v6, glam_s_v7)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 3
# arguments: ##D_new_new#17899_alt#17926 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#17898_alt#17907 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#17898_in_dense#17910 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#17899 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17897 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#17898 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #changed#17900 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17899_in_dense#17929 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#17899_alt#17926, ##D_new_new#17899_in_dense#17929, ##active#17898_alt#17907, ##active#17898_in_dense#17910, #D_new_new#17899, #D_prev#17897, #active#17898, #changed#17900, D, G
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
    Finch.@finch_kernel function kernel_de36d8160d1f4f48a361c6daa6ce2c74_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v9[] := true
        return v0,v9,v1,v2,v3,v4,v5,v6,v7,v8
    end
end)

function kernel_de36d8160d1f4f48a361c6daa6ce2c74(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_results = kernel_de36d8160d1f4f48a361c6daa6ce2c74_scalars(v0, v1, glam_s_v2, v3, v4, v5, glam_s_v6, v7, v8, glam_s_v9)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v6 ? v6 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 4
# arguments: ##active#17898_stored#17934 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#17898_stored#17935 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#17936 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#17937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#17899_size#17932 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#17899_size#17933 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#17899_alt#17926 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#17898_alt#17907 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#17899 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17897 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#17950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#17898 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17899_est#17938 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#17899_use_dense#17931 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#17899_alt#17926, ##D_new_new#17899_use_dense#17931, ##active#17898_alt#17907, #D_new_new#17899, #D_prev#17897, #G_stored#17937, #G_stored#17950, #active#17898, D, G
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0, Int64}(0)
        v5 = Finch.Scalar{0, Int64}(0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_c5c855b3c2c6467a82cc454642ac6c51_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14[] := min(((max(v0[],1) * max(min(v1[],v2[]),1)) * max(v3[],1)),(v4[] * v5[]))
        v15[] := (v14[] > (0.04 * (v4[] * v5[])))
        return v6,v15,v7,v8,v9,v3,v10,v11,v12,v13
    end
end)

function kernel_c5c855b3c2c6467a82cc454642ac6c51(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0, Int64}(glam_scalar_value(v5))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_results = kernel_c5c855b3c2c6467a82cc454642ac6c51_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, v8, v9, glam_s_v10, v11, v12, v13, glam_s_v14, glam_s_v15)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    return map(x -> x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v10 ? v10 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 5
# arguments: #active#17898 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17899_alt#17926 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#17898_alt#17907 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17897 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#17937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#17899 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17899_nnz_count#17930 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_new_new#17899_alt#17926, ##active#17898_alt#17907, #D_new_new#17899, #D_prev#17897, #G_stored#17937, #G_stored#17950, #active#17898, D, G, ##D_new_new#17899_nnz_count#17930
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
    Finch.@finch_kernel function kernel_ecee008c34694a4fb1fb9381e1b383d2_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13)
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

function kernel_ecee008c34694a4fb1fb9381e1b383d2(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v13)
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_results = kernel_ecee008c34694a4fb1fb9381e1b383d2_scalars(v0, v1, v2, v3, v4, glam_s_v5, glam_s_v6, v7, v8, glam_s_v9, v10, v11, v13)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x, glam_results)
end

# block kernel 6
# arguments: ##D_new_new#17899_stored#17939 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#17899_stored#17940 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#17899_size#17941 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#17899_size#17942 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#17899_alt#17926 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#17898_alt#17907 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#17899 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17897 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#17937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#17898 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17899_use_dense#17931 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#17899_to_sparse#17943 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#17899_alt#17926, ##D_new_new#17899_to_sparse#17943, ##D_new_new#17899_use_dense#17931, ##active#17898_alt#17907, #D_new_new#17899, #D_prev#17897, #G_stored#17937, #G_stored#17950, #active#17898, D, G
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Scalar{0, Int64}(0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Scalar{false, Bool}(false)
        v14 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_28f972ca7f6043d0a4ac2c2f27a99e66_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v13[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= !(v13[])
        return v4,v14,v13,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

function kernel_28f972ca7f6043d0a4ac2c2f27a99e66(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v13 = Finch.Scalar{false, Bool}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{false, Bool}(glam_scalar_value(v14))
    glam_results = kernel_28f972ca7f6043d0a4ac2c2f27a99e66_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, v5, v6, v7, glam_s_v8, glam_s_v9, v10, v11, v12, glam_s_v13, glam_s_v14)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    return map(x -> x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 7
# arguments: #D_new_new#17899 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17899_use_dense#17931 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#17898_alt#17907 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17897 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#17937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#17898 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17899_alt#17926 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#17899_alt#17926, ##D_new_new#17899_use_dense#17931, ##active#17898_alt#17907, #D_new_new#17899, #D_prev#17897, #G_stored#17937, #G_stored#17950, #active#17898, D, G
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
    Finch.@finch_kernel function kernel_d98ef170aaee41739b9894c7304f0563_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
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

function kernel_d98ef170aaee41739b9894c7304f0563(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_results = kernel_d98ef170aaee41739b9894c7304f0563_scalars(v0, glam_s_v1, v2, v3, glam_s_v4, glam_s_v5, v6, v7, v8, v9, v10, v11)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    return map(x -> x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 8
# arguments: #active#17898 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17899_use_dense#17931 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#17898_alt#17907 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#17899 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17897 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#17937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17899_alt#17926 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#17899_alt#17926, ##D_new_new#17899_use_dense#17931, ##active#17898_alt#17907, #D_new_new#17899, #D_prev#17897, #G_stored#17937, #G_stored#17950, #active#17898, D, G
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
    Finch.@finch_kernel function kernel_abf89149196348bc8bba636b2bf2b85b_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13)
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

function kernel_abf89149196348bc8bba636b2bf2b85b(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v13)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_results = kernel_abf89149196348bc8bba636b2bf2b85b_scalars(v0, v1, glam_s_v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, v11, v13)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 9
# arguments: ##D_new_new#17899_use_dense#17931 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#17899_alt#17926 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#17898_alt#17907 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#17899 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17897 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#17937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#17898 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17899_in_dense#17929 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#17899_alt#17926, ##D_new_new#17899_in_dense#17929, ##active#17898_alt#17907, #D_new_new#17899, #D_prev#17897, #G_stored#17937, #G_stored#17950, #active#17898, D, G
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
    Finch.@finch_kernel function kernel_73cf4b3737bf4e078dcc0c2840bec003_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10 .= false
        v10[] <<Finch.initwrite(false)>>= v0[]
        return v1,v10,v2,v3,v4,v5,v6,v7,v8,v9
    end
end)

function kernel_73cf4b3737bf4e078dcc0c2840bec003(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_results = kernel_73cf4b3737bf4e078dcc0c2840bec003_scalars(glam_s_v0, v1, v2, v3, v4, glam_s_v5, glam_s_v6, v7, v8, v9, glam_s_v10)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 10
# arguments: ###active#17898_alt#17907_size#17947 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#17898_alt#17907_stored#17948 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#17949 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#17950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#17899_size#17945 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#17899_size#17946 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#17899_alt#17926 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#17898_alt#17907 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#17899 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17897 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#17937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#17898 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17899_est#17951 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#17899_use_dense#17944 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#17899_alt#17926, ##D_new_new#17899_use_dense#17944, ##active#17898_alt#17907, #D_new_new#17899, #D_prev#17897, #G_stored#17937, #G_stored#17950, #active#17898, D, G
eval(let
        v0 = Finch.Scalar{0, Int64}(0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0, Int64}(0)
        v5 = Finch.Scalar{0, Int64}(0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_cf3d62ca72e94fcdbf0f9b166e81f721_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14[] := min(((max(v0[],1) * max(min(v1[],v2[]),1)) * max(v3[],1)),(v4[] * v5[]))
        v15[] := (v14[] > (0.04 * (v4[] * v5[])))
        return v6,v15,v7,v8,v9,v10,v3,v11,v12,v13
    end
end)

function kernel_cf3d62ca72e94fcdbf0f9b166e81f721(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v0 = Finch.Scalar{0, Int64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0, Int64}(glam_scalar_value(v5))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_results = kernel_cf3d62ca72e94fcdbf0f9b166e81f721_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, v8, v9, glam_s_v10, v11, v12, v13, glam_s_v14, glam_s_v15)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    return map(x -> x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v10 ? v10 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 11
# arguments: ##active#17898_alt#17907 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17899_alt#17926 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17897 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#17937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#17898 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#17899 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17899_nnz_count#17930 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_new_new#17899_alt#17926, ##active#17898_alt#17907, #D_new_new#17899, #D_prev#17897, #G_stored#17937, #G_stored#17950, #active#17898, D, G, ##D_new_new#17899_nnz_count#17930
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
    Finch.@finch_kernel function kernel_af5ab75454b742469dcd73a5647a4095_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13)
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

function kernel_af5ab75454b742469dcd73a5647a4095(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v13)
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_results = kernel_af5ab75454b742469dcd73a5647a4095_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, v7, v8, glam_s_v9, v10, v11, v13)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 12
# arguments: ##D_new_new#17899_stored#17952 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#17899_stored#17953 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#17899_size#17954 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#17899_size#17955 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#17899_alt#17926 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#17898_alt#17907 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#17899 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17897 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#17937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#17898 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17899_use_dense#17944 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#17899_to_sparse#17956 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#17899_alt#17926, ##D_new_new#17899_to_sparse#17956, ##D_new_new#17899_use_dense#17944, ##active#17898_alt#17907, #D_new_new#17899, #D_prev#17897, #G_stored#17937, #G_stored#17950, #active#17898, D, G
# reuses kernel_28f972ca7f6043d0a4ac2c2f27a99e66

# block kernel 13
# arguments: #D_new_new#17899 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17899_use_dense#17944 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#17898_alt#17907 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17897 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#17937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#17898 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17899_alt#17926 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#17899_alt#17926, ##D_new_new#17899_use_dense#17944, ##active#17898_alt#17907, #D_new_new#17899, #D_prev#17897, #G_stored#17937, #G_stored#17950, #active#17898, D, G
# reuses kernel_d98ef170aaee41739b9894c7304f0563

# block kernel 14
# arguments: ##active#17898_alt#17907 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17899_use_dense#17944 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#17899 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17897 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#17937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#17898 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17899_alt#17926 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#17899_alt#17926, ##D_new_new#17899_use_dense#17944, ##active#17898_alt#17907, #D_new_new#17899, #D_prev#17897, #G_stored#17937, #G_stored#17950, #active#17898, D, G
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
    Finch.@finch_kernel function kernel_0d7e7ac063ff41789a52b845a702b37f_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13)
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

function kernel_0d7e7ac063ff41789a52b845a702b37f(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v13)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_results = kernel_0d7e7ac063ff41789a52b845a702b37f_scalars(v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, v7, v8, v9, v10, v11, v13)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    return map(x -> x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 15
# arguments: ##D_new_new#17899_use_dense#17944 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#17899_alt#17926 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#17898_alt#17907 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#17899 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17897 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#17937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#17898 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17899_in_dense#17929 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#17899_alt#17926, ##D_new_new#17899_in_dense#17929, ##active#17898_alt#17907, #D_new_new#17899, #D_prev#17897, #G_stored#17937, #G_stored#17950, #active#17898, D, G
# reuses kernel_73cf4b3737bf4e078dcc0c2840bec003

# block kernel 16
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#17899 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17899_alt#17926 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17899_in_dense#17929 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#17898_alt#17907 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17897 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#17937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#17898 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#17899_alt#17926, ##D_new_new#17899_in_dense#17929, ##active#17898_alt#17907, #D_new_new#17899, #D_prev#17897, #G_stored#17937, #G_stored#17950, #active#17898, D, G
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
    Finch.@finch_kernel function kernel_6b3eea50c56c45fe914cbc8db76b9347_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        for v24 = 1:v10
            for v25 = 1:v11
                v0[v25,v24] <<min>>= v1[v25,v24]
            end
        end
        return v2,v3,v4,v1,v5,v6,v7,v8,v0,v9
    end
end)

function kernel_6b3eea50c56c45fe914cbc8db76b9347(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_results = kernel_6b3eea50c56c45fe914cbc8db76b9347_scalars(v0, v1, v2, glam_s_v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, v11)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 17
# arguments: #D_stored#17915 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_stored#17916 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#17899_stored#17917 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#17899_stored#17918 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#17898_size#17913 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#17898_size#17914 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#17899_alt#17926 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17899_in_dense#17929 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#17898_alt#17907 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#17899 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17897 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#17937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#17898 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#17898_est#17919 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#17898_use_dense#17912 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#17899_alt#17926, ##D_new_new#17899_in_dense#17929, ##active#17898_alt#17907, ##active#17898_use_dense#17912, #D_new_new#17899, #D_prev#17897, #G_stored#17937, #G_stored#17950, #active#17898, D, G
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0, Int64}(0)
        v5 = Finch.Scalar{0, Int64}(0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Scalar{false, Bool}(false)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Scalar{0.0, Float64}(0.0)
        v17 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_23e81364448749e6b7fee7af0313cf24_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16[] := min(min((v0[] * v1[]),(v2[] * v3[])),(v4[] * v5[]))
        v17[] := (v16[] > (0.04 * (v4[] * v5[])))
        return v6,v7,v8,v17,v9,v10,v11,v12,v13,v14,v15
    end
end)

function kernel_23e81364448749e6b7fee7af0313cf24(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0, Int64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v16 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v16))
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_results = kernel_23e81364448749e6b7fee7af0313cf24_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, v8, v9, v10, glam_s_v11, glam_s_v12, v13, v14, v15, glam_s_v16, glam_s_v17)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v17, glam_s_v17)
    return map(x -> x === glam_s_v17 ? v17 : x === glam_s_v16 ? v16 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 18
# arguments: #D_new_new#17899 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17897 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17899_alt#17926 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17899_in_dense#17929 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#17898_alt#17907 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#17937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#17898 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17898_nnz_count#17911 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_new_new#17899_alt#17926, ##D_new_new#17899_in_dense#17929, ##active#17898_alt#17907, #D_new_new#17899, #D_prev#17897, #G_stored#17937, #G_stored#17950, #active#17898, D, G, ##active#17898_nnz_count#17911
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
    Finch.@finch_kernel function kernel_1e795cf2c94745a88f6eb70365ba5d8d_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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

function kernel_1e795cf2c94745a88f6eb70365ba5d8d(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_results = kernel_1e795cf2c94745a88f6eb70365ba5d8d_scalars(v0, v1, v2, v3, glam_s_v4, v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10, v11, v12)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 19
# arguments: ##active#17898_stored#17920 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#17898_stored#17921 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#17898_size#17922 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#17898_size#17923 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#17899_alt#17926 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17899_in_dense#17929 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#17898_alt#17907 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#17899 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17897 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#17937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#17898 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#17898_use_dense#17912 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#17898_to_sparse#17924 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#17899_alt#17926, ##D_new_new#17899_in_dense#17929, ##active#17898_alt#17907, ##active#17898_to_sparse#17924, ##active#17898_use_dense#17912, #D_new_new#17899, #D_prev#17897, #G_stored#17937, #G_stored#17950, #active#17898, D, G
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Scalar{0, Int64}(0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Scalar{false, Bool}(false)
        v15 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_43fd694a5ec54ebea52de2927d698ca9_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= !(v14[])
        return v4,v5,v6,v15,v14,v7,v8,v9,v10,v11,v12,v13
    end
end)

function kernel_43fd694a5ec54ebea52de2927d698ca9(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v14 = Finch.Scalar{false, Bool}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_results = kernel_43fd694a5ec54ebea52de2927d698ca9_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, glam_s_v5, v6, v7, v8, glam_s_v9, glam_s_v10, v11, v12, v13, glam_s_v14, glam_s_v15)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    return map(x -> x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 20
# arguments: #active#17898 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17899_alt#17926 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17899_in_dense#17929 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#17898_use_dense#17912 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#17899 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17897 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#17937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#17898_alt#17907 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#17899_alt#17926, ##D_new_new#17899_in_dense#17929, ##active#17898_alt#17907, ##active#17898_use_dense#17912, #D_new_new#17899, #D_prev#17897, #G_stored#17937, #G_stored#17950, #active#17898, D, G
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
    Finch.@finch_kernel function kernel_50fa8cbff6d44d2fb99b77a635bf75ce_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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

function kernel_50fa8cbff6d44d2fb99b77a635bf75ce(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_results = kernel_50fa8cbff6d44d2fb99b77a635bf75ce_scalars(v0, v1, glam_s_v2, glam_s_v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, v11, v12)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 21
# arguments: #D_new_new#17899 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17897 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17899_alt#17926 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17899_in_dense#17929 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#17898_use_dense#17912 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#17937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#17898 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#17898_alt#17907 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#17899_alt#17926, ##D_new_new#17899_in_dense#17929, ##active#17898_alt#17907, ##active#17898_use_dense#17912, #D_new_new#17899, #D_prev#17897, #G_stored#17937, #G_stored#17950, #active#17898, D, G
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
    Finch.@finch_kernel function kernel_41ccca1edcb74f10b94d28b8c94d90ff_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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

function kernel_41ccca1edcb74f10b94d28b8c94d90ff(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_results = kernel_41ccca1edcb74f10b94d28b8c94d90ff_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, v10, v11, v12)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 22
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17899_alt#17926 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17899_in_dense#17929 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#17898_alt#17907 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#17899 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17897 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#17937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#17898 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#17899_alt#17926, ##D_new_new#17899_in_dense#17929, ##active#17898_alt#17907, #D_new_new#17899, #D_prev#17897, #G_stored#17937, #G_stored#17950, #active#17898, D, G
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
    Finch.@finch_kernel function kernel_e66ff356f1a14f2c8f1e18f88cbd8e71_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        for v24 = 1:v10
            for v25 = 1:v11
                v0[v25,v24] <<min>>= v1[v25,v24]
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v0,v9
    end
end)

function kernel_e66ff356f1a14f2c8f1e18f88cbd8e71(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_results = kernel_e66ff356f1a14f2c8f1e18f88cbd8e71_scalars(v0, v1, glam_s_v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, v11)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 23
# arguments: #D_stored#17915 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_stored#17916 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#17899_stored#17917 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#17899_stored#17918 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#17898_size#17913 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#17898_size#17914 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#17899_alt#17926 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17899_in_dense#17929 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#17898_alt#17907 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#17899 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17897 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#17937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#17898 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#17898_est#17919 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#17898_use_dense#17912 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#17899_alt#17926, ##D_new_new#17899_in_dense#17929, ##active#17898_alt#17907, ##active#17898_use_dense#17912, #D_new_new#17899, #D_prev#17897, #G_stored#17937, #G_stored#17950, #active#17898, D, G
# reuses kernel_23e81364448749e6b7fee7af0313cf24

# block kernel 24
# arguments: ##D_new_new#17899_alt#17926 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17897 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17899_in_dense#17929 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#17898_alt#17907 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#17899 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#17937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#17898 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17898_nnz_count#17911 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_new_new#17899_alt#17926, ##D_new_new#17899_in_dense#17929, ##active#17898_alt#17907, #D_new_new#17899, #D_prev#17897, #G_stored#17937, #G_stored#17950, #active#17898, D, G, ##active#17898_nnz_count#17911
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
    Finch.@finch_kernel function kernel_50075fbc754a478587e526b54c075a93_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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

function kernel_50075fbc754a478587e526b54c075a93(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_results = kernel_50075fbc754a478587e526b54c075a93_scalars(v0, v1, v2, glam_s_v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10, v11, v12)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 25
# arguments: ##active#17898_stored#17920 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#17898_stored#17921 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#17898_size#17922 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#17898_size#17923 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#17899_alt#17926 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17899_in_dense#17929 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#17898_alt#17907 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#17899 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17897 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#17937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#17898 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#17898_use_dense#17912 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#17898_to_sparse#17924 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#17899_alt#17926, ##D_new_new#17899_in_dense#17929, ##active#17898_alt#17907, ##active#17898_to_sparse#17924, ##active#17898_use_dense#17912, #D_new_new#17899, #D_prev#17897, #G_stored#17937, #G_stored#17950, #active#17898, D, G
# reuses kernel_43fd694a5ec54ebea52de2927d698ca9

# block kernel 26
# arguments: #active#17898 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17899_alt#17926 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17899_in_dense#17929 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#17898_use_dense#17912 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#17899 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17897 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#17937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#17898_alt#17907 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#17899_alt#17926, ##D_new_new#17899_in_dense#17929, ##active#17898_alt#17907, ##active#17898_use_dense#17912, #D_new_new#17899, #D_prev#17897, #G_stored#17937, #G_stored#17950, #active#17898, D, G
# reuses kernel_50fa8cbff6d44d2fb99b77a635bf75ce

# block kernel 27
# arguments: ##D_new_new#17899_alt#17926 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17897 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17899_in_dense#17929 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#17898_use_dense#17912 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#17899 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#17937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#17898 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#17898_alt#17907 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#17899_alt#17926, ##D_new_new#17899_in_dense#17929, ##active#17898_alt#17907, ##active#17898_use_dense#17912, #D_new_new#17899, #D_prev#17897, #G_stored#17937, #G_stored#17950, #active#17898, D, G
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
    Finch.@finch_kernel function kernel_091f710019ba41ebaabd295d343d848a_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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

function kernel_091f710019ba41ebaabd295d343d848a(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_results = kernel_091f710019ba41ebaabd295d343d848a_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, v11, v12)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 28
# arguments: ##active#17898_use_dense#17912 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#17899_alt#17926 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17899_in_dense#17929 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#17898_alt#17907 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#17899 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17897 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#17937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#17898 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#17898_in_dense#17910 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#17899_alt#17926, ##D_new_new#17899_in_dense#17929, ##active#17898_alt#17907, ##active#17898_in_dense#17910, ##active#17898_use_dense#17912, #D_new_new#17899, #D_prev#17897, #G_stored#17937, #G_stored#17950, #active#17898, D, G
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
    Finch.@finch_kernel function kernel_e4e8e7172f0146b9948ea7e587ecc309_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v11,v0,v4,v5,v6,v7,v8,v9,v10
    end
end)

function kernel_e4e8e7172f0146b9948ea7e587ecc309(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_results = kernel_e4e8e7172f0146b9948ea7e587ecc309_scalars(glam_s_v0, v1, glam_s_v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, glam_s_v11)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 29
# arguments: #active#17898 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17897 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17899_alt#17926 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17899_in_dense#17929 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#17898_alt#17907 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#17898_in_dense#17910 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#17899 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#17937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#17900 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#17899_alt#17926, ##D_new_new#17899_in_dense#17929, ##active#17898_alt#17907, ##active#17898_in_dense#17910, #D_new_new#17899, #D_prev#17897, #G_stored#17937, #G_stored#17950, #active#17898, #changed#17900, D, G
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
    Finch.@finch_kernel function kernel_18f1a2354e284a8686c8d05d42c38167_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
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

function kernel_18f1a2354e284a8686c8d05d42c38167(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_results = kernel_18f1a2354e284a8686c8d05d42c38167_scalars(v0, v1, v2, v3, glam_s_v4, v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, v10, glam_s_v11, v12, v13)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 30
# arguments: ##active#17898_alt#17907 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17897 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17899_alt#17926 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17899_in_dense#17929 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#17898_in_dense#17910 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#17899 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#17937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#17898 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#17900 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#17899_alt#17926, ##D_new_new#17899_in_dense#17929, ##active#17898_alt#17907, ##active#17898_in_dense#17910, #D_new_new#17899, #D_prev#17897, #G_stored#17937, #G_stored#17950, #active#17898, #changed#17900, D, G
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
    Finch.@finch_kernel function kernel_be9270ae339c43348facf0de667a1cde_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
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

function kernel_be9270ae339c43348facf0de667a1cde(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_results = kernel_be9270ae339c43348facf0de667a1cde_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, v9, v10, glam_s_v11, v12, v13)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 31
# arguments: ##active#17898_in_dense#17910 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#17899_in_dense#17929 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17898_in_alt#17925 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#17899_in_dense#17929, ##active#17898_in_alt#17925, D
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Scalar{false, Bool}(false)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_3cdcd8d2af8a483fafe743ec4df29bec_scalars(v0,v1,v2,v3)
        v3 .= false
        v3[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v3,v2
    end
end)

function kernel_3cdcd8d2af8a483fafe743ec4df29bec(v0, v1, v2, v3)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_results = kernel_3cdcd8d2af8a483fafe743ec4df29bec_scalars(glam_s_v0, glam_s_v1, v2, glam_s_v3)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    return map(x -> x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 32
# arguments: ##D_new_new#17899_in_dense#17929 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17899_in_alt#17957 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#17899_in_alt#17957, D
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_3bfd96c7dc7743dbb2448054f132a234_scalars(v0,v1,v2)
        v2 .= false
        v2[] <<Finch.initwrite(false)>>= !(v0[])
        return v2,v1
    end
end)

function kernel_3bfd96c7dc7743dbb2448054f132a234(v0, v1, v2)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_results = kernel_3bfd96c7dc7743dbb2448054f132a234_scalars(glam_s_v0, v1, glam_s_v2)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    return map(x -> x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

glam_alloc_1(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Vector{Float64}(undef, d1 * d2)), d2), d1))
const GLAM_POOL_1 = glam_pool(typeof(glam_alloc_1(1, 1)))
glam_alloc_2() = Finch.Tensor(Finch.ElementLevel(0, Vector{Int64}(undef, 1)))
const GLAM_POOL_2 = glam_pool(typeof(glam_alloc_2()))
glam_alloc_3() = Finch.Tensor(Finch.ElementLevel(false, Vector{Bool}(undef, 1)))
const GLAM_POOL_3 = glam_pool(typeof(glam_alloc_3()))
glam_alloc_4() = Finch.Tensor(Finch.ElementLevel(0.0, Vector{Float64}(undef, 1)))
const GLAM_POOL_4 = glam_pool(typeof(glam_alloc_4()))
glam_alloc_5(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), d1 * d2)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), zeros(Bool, d1 * d2), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_5 = glam_pool(typeof(glam_alloc_5(1, 1)))

function multi_source_sssp(G, S)
    local nS0, nG0, D_new, D, _active_17898, _D_prev_17897, __active_17898_nnz_count_17911, _init_arg_17905, _init_arg_17906, _D_new_new_17899, __D_new_new_17899_nnz_count_17930, _changed_17900, _init_arg_17908, _init_arg_17909, __active_17898_alt_17907, __active_17898_in_dense_17910, _init_arg_17927, _init_arg_17928, __D_new_new_17899_alt_17926, __D_new_new_17899_in_dense_17929, _G_stored_17937, _G_stored_17950, __D_new_new_17899_size_17932, __D_new_new_17899_size_17933, __active_17898_stored_17934, __active_17898_stored_17935, _G_size_17936, __D_new_new_17899_est_17938, __D_new_new_17899_use_dense_17931, __D_new_new_17899_stored_17939, __D_new_new_17899_stored_17940, __D_new_new_17899_size_17941, __D_new_new_17899_size_17942, __D_new_new_17899_to_sparse_17943, __D_new_new_17899_size_17945, __D_new_new_17899_size_17946, ___active_17898_alt_17907_size_17947, ___active_17898_alt_17907_stored_17948, _G_size_17949, __D_new_new_17899_est_17951, __D_new_new_17899_use_dense_17944, __D_new_new_17899_stored_17952, __D_new_new_17899_stored_17953, __D_new_new_17899_size_17954, __D_new_new_17899_size_17955, __D_new_new_17899_to_sparse_17956, __active_17898_size_17913, __active_17898_size_17914, _D_stored_17915, _D_stored_17916, __D_new_new_17899_stored_17917, __D_new_new_17899_stored_17918, __active_17898_est_17919, __active_17898_use_dense_17912, __active_17898_stored_17920, __active_17898_stored_17921, __active_17898_size_17922, __active_17898_size_17923, __active_17898_to_sparse_17924, __active_17898_in_alt_17925, __D_new_new_17899_in_alt_17957
    glam_args = (G, S, )
    nS0 = glam_size(S, 0)
    nG0 = glam_size(G, 0)
    D_new = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(nS0[]) * Int(nG0[]))), Int(nG0[])), Int(nS0[])))
    nG0 = glam_release!(nG0, glam_args)
    nS0 = glam_release!(nS0, glam_args)
    D = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(S, 0), finch_size(S, 1), ))
    _active_17898 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(S, 0), finch_size(S, 1), ))
    _D_prev_17897 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(S, 0), finch_size(S, 1), ))
    __active_17898_nnz_count_17911 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    (_D_prev_17897, _active_17898, D, D_new, G, __active_17898_nnz_count_17911, ) = kernel_8274aec0feae4da3a8cd106a4962b49d(S, D_new, G, D, _active_17898, _D_prev_17897, __active_17898_nnz_count_17911, finch_size(S, 0), finch_size(S, 1))
    _init_arg_17905 = glam_size(D_new, 0)
    _init_arg_17906 = glam_size(D_new, 1)
    D_new = glam_release!(D_new, glam_args)
    _D_new_new_17899 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_17905[]) * Int(_init_arg_17906[]))), Int(_init_arg_17906[])), Int(_init_arg_17905[])))
    _init_arg_17905 = glam_release!(_init_arg_17905, glam_args)
    _init_arg_17906 = glam_release!(_init_arg_17906, glam_args)
    __D_new_new_17899_nnz_count_17930 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    _changed_17900 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_D_new_new_17899, _D_prev_17897, _active_17898, _changed_17900, D, G, ) = kernel_38fe92ecf5df4159909d8e075c4f2ea8(_D_new_new_17899, _D_prev_17897, _active_17898, D, G, _changed_17900)
    _init_arg_17908 = glam_size(_active_17898, 0)
    _init_arg_17909 = glam_size(_active_17898, 1)
    __active_17898_alt_17907 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_17908[]) * Int(_init_arg_17909[]))), Int(_init_arg_17909[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_17908[]) + 1)), zeros(Bool, Int(_init_arg_17908[]) * Int(_init_arg_17909[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_17908[])))
    _init_arg_17908 = glam_release!(_init_arg_17908, glam_args)
    _init_arg_17909 = glam_release!(_init_arg_17909, glam_args)
    __active_17898_in_dense_17910 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__active_17898_alt_17907, __active_17898_in_dense_17910, _D_new_new_17899, _D_prev_17897, _active_17898, _changed_17900, D, G, ) = kernel_215d9c19a01e412bb49942f02969c626(__active_17898_alt_17907, _D_new_new_17899, _D_prev_17897, _active_17898, _changed_17900, D, G, __active_17898_in_dense_17910)
    _init_arg_17927 = glam_size(_D_new_new_17899, 0)
    _init_arg_17928 = glam_size(_D_new_new_17899, 1)
    __D_new_new_17899_alt_17926 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_17927[]) * Int(_init_arg_17928[]))), Int(_init_arg_17928[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_17927[]) + 1)), zeros(Bool, Int(_init_arg_17927[]) * Int(_init_arg_17928[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_17927[])))
    _init_arg_17927 = glam_release!(_init_arg_17927, glam_args)
    _init_arg_17928 = glam_release!(_init_arg_17928, glam_args)
    __D_new_new_17899_in_dense_17929 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__D_new_new_17899_alt_17926, __D_new_new_17899_in_dense_17929, __active_17898_alt_17907, __active_17898_in_dense_17910, _D_new_new_17899, _D_prev_17897, _active_17898, _changed_17900, D, G, ) = kernel_de36d8160d1f4f48a361c6daa6ce2c74(__D_new_new_17899_alt_17926, __active_17898_alt_17907, __active_17898_in_dense_17910, _D_new_new_17899, _D_prev_17897, _active_17898, _changed_17900, D, G, __D_new_new_17899_in_dense_17929)
    _G_stored_17937 = glam_dimension_size(G, 1)
    _G_stored_17950 = glam_dimension_size(G, 1)
    while _changed_17900[]
        _changed_17900 = glam_release!(_changed_17900, glam_args)
        __D_new_new_17899_in_dense_17929 = glam_release!(__D_new_new_17899_in_dense_17929, glam_args)
        if __active_17898_in_dense_17910[]
            __active_17898_in_dense_17910 = glam_release!(__active_17898_in_dense_17910, glam_args)
            __D_new_new_17899_size_17932 = glam_size(_D_new_new_17899, 0)
            __D_new_new_17899_size_17933 = glam_size(_D_new_new_17899, 1)
            __active_17898_stored_17934 = glam_nnz(_active_17898, __active_17898_nnz_count_17911, 0)
            __active_17898_stored_17935 = glam_nnz(_active_17898, __active_17898_nnz_count_17911, 1)
            _G_size_17936 = glam_size(G, 0)
            __D_new_new_17899_est_17938 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            __D_new_new_17899_use_dense_17931 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__D_new_new_17899_alt_17926, __D_new_new_17899_use_dense_17931, __active_17898_alt_17907, _D_new_new_17899, _D_prev_17897, _G_stored_17937, _G_stored_17950, _active_17898, D, G, ) = kernel_c5c855b3c2c6467a82cc454642ac6c51(__active_17898_stored_17934, __active_17898_stored_17935, _G_size_17936, _G_stored_17937, __D_new_new_17899_size_17932, __D_new_new_17899_size_17933, __D_new_new_17899_alt_17926, __active_17898_alt_17907, _D_new_new_17899, _D_prev_17897, _G_stored_17950, _active_17898, D, G, __D_new_new_17899_est_17938, __D_new_new_17899_use_dense_17931)
            __D_new_new_17899_est_17938 = glam_release!(__D_new_new_17899_est_17938, glam_args)
            __D_new_new_17899_size_17932 = glam_release!(__D_new_new_17899_size_17932, glam_args)
            __D_new_new_17899_size_17933 = glam_release!(__D_new_new_17899_size_17933, glam_args)
            __active_17898_stored_17934 = glam_release!(__active_17898_stored_17934, glam_args)
            __active_17898_stored_17935 = glam_release!(__active_17898_stored_17935, glam_args)
            _G_size_17936 = glam_release!(_G_size_17936, glam_args)
            if __D_new_new_17899_use_dense_17931[]
                __D_new_new_17899_nnz_count_17930 = glam_release!(__D_new_new_17899_nnz_count_17930, glam_args)
                _D_new_new_17899 = glam_release!(_D_new_new_17899, glam_args)
                _D_new_new_17899 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_active_17898, 0), finch_size(G, 1), ))
                __D_new_new_17899_nnz_count_17930 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__D_new_new_17899_alt_17926, __active_17898_alt_17907, _D_new_new_17899, _D_prev_17897, _G_stored_17937, _G_stored_17950, _active_17898, D, G, __D_new_new_17899_nnz_count_17930, ) = kernel_ecee008c34694a4fb1fb9381e1b383d2(_active_17898, G, __D_new_new_17899_alt_17926, __active_17898_alt_17907, _D_prev_17897, _G_stored_17937, _G_stored_17950, D, _D_new_new_17899, __D_new_new_17899_nnz_count_17930, finch_size(_active_17898, 0), finch_size(_active_17898, 1), finch_size(G, 1))
                __D_new_new_17899_use_dense_17931 = glam_release!(__D_new_new_17899_use_dense_17931, glam_args)
                __D_new_new_17899_stored_17939 = glam_nnz(_D_new_new_17899, __D_new_new_17899_nnz_count_17930, 0)
                __D_new_new_17899_stored_17940 = glam_nnz(_D_new_new_17899, __D_new_new_17899_nnz_count_17930, 1)
                __D_new_new_17899_size_17941 = glam_size(_D_new_new_17899, 0)
                __D_new_new_17899_size_17942 = glam_size(_D_new_new_17899, 1)
                __D_new_new_17899_use_dense_17931 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __D_new_new_17899_to_sparse_17943 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_new_new_17899_alt_17926, __D_new_new_17899_to_sparse_17943, __D_new_new_17899_use_dense_17931, __active_17898_alt_17907, _D_new_new_17899, _D_prev_17897, _G_stored_17937, _G_stored_17950, _active_17898, D, G, ) = kernel_28f972ca7f6043d0a4ac2c2f27a99e66(__D_new_new_17899_stored_17939, __D_new_new_17899_stored_17940, __D_new_new_17899_size_17941, __D_new_new_17899_size_17942, __D_new_new_17899_alt_17926, __active_17898_alt_17907, _D_new_new_17899, _D_prev_17897, _G_stored_17937, _G_stored_17950, _active_17898, D, G, __D_new_new_17899_use_dense_17931, __D_new_new_17899_to_sparse_17943)
                __D_new_new_17899_size_17941 = glam_release!(__D_new_new_17899_size_17941, glam_args)
                __D_new_new_17899_size_17942 = glam_release!(__D_new_new_17899_size_17942, glam_args)
                __D_new_new_17899_stored_17939 = glam_release!(__D_new_new_17899_stored_17939, glam_args)
                __D_new_new_17899_stored_17940 = glam_release!(__D_new_new_17899_stored_17940, glam_args)
                if __D_new_new_17899_to_sparse_17943[]
                    __D_new_new_17899_to_sparse_17943 = glam_release!(__D_new_new_17899_to_sparse_17943, glam_args)
                    __D_new_new_17899_alt_17926 = glam_release!(__D_new_new_17899_alt_17926, glam_args)
                    __D_new_new_17899_alt_17926 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_D_new_new_17899, 0), finch_size(_D_new_new_17899, 1), ))
                    (__D_new_new_17899_alt_17926, __D_new_new_17899_use_dense_17931, __active_17898_alt_17907, _D_new_new_17899, _D_prev_17897, _G_stored_17937, _G_stored_17950, _active_17898, D, G, ) = kernel_d98ef170aaee41739b9894c7304f0563(_D_new_new_17899, __D_new_new_17899_use_dense_17931, __active_17898_alt_17907, _D_prev_17897, _G_stored_17937, _G_stored_17950, _active_17898, D, G, __D_new_new_17899_alt_17926, finch_size(_D_new_new_17899, 0), finch_size(_D_new_new_17899, 1))
                else
                    __D_new_new_17899_to_sparse_17943 = glam_release!(__D_new_new_17899_to_sparse_17943, glam_args)
                end
            else
                __D_new_new_17899_alt_17926 = glam_release!(__D_new_new_17899_alt_17926, glam_args)
                __D_new_new_17899_alt_17926 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_active_17898, 0), finch_size(G, 1), ))
                (__D_new_new_17899_alt_17926, __D_new_new_17899_use_dense_17931, __active_17898_alt_17907, _D_new_new_17899, _D_prev_17897, _G_stored_17937, _G_stored_17950, _active_17898, D, G, ) = kernel_abf89149196348bc8bba636b2bf2b85b(_active_17898, G, __D_new_new_17899_use_dense_17931, __active_17898_alt_17907, _D_new_new_17899, _D_prev_17897, _G_stored_17937, _G_stored_17950, D, __D_new_new_17899_alt_17926, finch_size(_active_17898, 0), finch_size(_active_17898, 1), finch_size(G, 1))
            end
            __D_new_new_17899_in_dense_17929 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__D_new_new_17899_alt_17926, __D_new_new_17899_in_dense_17929, __active_17898_alt_17907, _D_new_new_17899, _D_prev_17897, _G_stored_17937, _G_stored_17950, _active_17898, D, G, ) = kernel_73cf4b3737bf4e078dcc0c2840bec003(__D_new_new_17899_use_dense_17931, __D_new_new_17899_alt_17926, __active_17898_alt_17907, _D_new_new_17899, _D_prev_17897, _G_stored_17937, _G_stored_17950, _active_17898, D, G, __D_new_new_17899_in_dense_17929)
            __D_new_new_17899_use_dense_17931 = glam_release!(__D_new_new_17899_use_dense_17931, glam_args)
        else
            __active_17898_in_dense_17910 = glam_release!(__active_17898_in_dense_17910, glam_args)
            __D_new_new_17899_size_17945 = glam_size(_D_new_new_17899, 0)
            __D_new_new_17899_size_17946 = glam_size(_D_new_new_17899, 1)
            ___active_17898_alt_17907_size_17947 = glam_size(__active_17898_alt_17907, 0)
            ___active_17898_alt_17907_stored_17948 = glam_dimension_size(__active_17898_alt_17907, 1)
            _G_size_17949 = glam_size(G, 0)
            __D_new_new_17899_est_17951 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            __D_new_new_17899_use_dense_17944 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__D_new_new_17899_alt_17926, __D_new_new_17899_use_dense_17944, __active_17898_alt_17907, _D_new_new_17899, _D_prev_17897, _G_stored_17937, _G_stored_17950, _active_17898, D, G, ) = kernel_cf3d62ca72e94fcdbf0f9b166e81f721(___active_17898_alt_17907_size_17947, ___active_17898_alt_17907_stored_17948, _G_size_17949, _G_stored_17950, __D_new_new_17899_size_17945, __D_new_new_17899_size_17946, __D_new_new_17899_alt_17926, __active_17898_alt_17907, _D_new_new_17899, _D_prev_17897, _G_stored_17937, _active_17898, D, G, __D_new_new_17899_est_17951, __D_new_new_17899_use_dense_17944)
            ___active_17898_alt_17907_size_17947 = glam_release!(___active_17898_alt_17907_size_17947, glam_args)
            ___active_17898_alt_17907_stored_17948 = glam_release!(___active_17898_alt_17907_stored_17948, glam_args)
            __D_new_new_17899_est_17951 = glam_release!(__D_new_new_17899_est_17951, glam_args)
            __D_new_new_17899_size_17945 = glam_release!(__D_new_new_17899_size_17945, glam_args)
            __D_new_new_17899_size_17946 = glam_release!(__D_new_new_17899_size_17946, glam_args)
            _G_size_17949 = glam_release!(_G_size_17949, glam_args)
            if __D_new_new_17899_use_dense_17944[]
                __D_new_new_17899_nnz_count_17930 = glam_release!(__D_new_new_17899_nnz_count_17930, glam_args)
                _D_new_new_17899 = glam_release!(_D_new_new_17899, glam_args)
                _D_new_new_17899 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_17898_alt_17907, 0), finch_size(G, 1), ))
                __D_new_new_17899_nnz_count_17930 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__D_new_new_17899_alt_17926, __active_17898_alt_17907, _D_new_new_17899, _D_prev_17897, _G_stored_17937, _G_stored_17950, _active_17898, D, G, __D_new_new_17899_nnz_count_17930, ) = kernel_af5ab75454b742469dcd73a5647a4095(__active_17898_alt_17907, G, __D_new_new_17899_alt_17926, _D_prev_17897, _G_stored_17937, _G_stored_17950, _active_17898, D, _D_new_new_17899, __D_new_new_17899_nnz_count_17930, finch_size(__active_17898_alt_17907, 0), finch_size(__active_17898_alt_17907, 1), finch_size(G, 1))
                __D_new_new_17899_use_dense_17944 = glam_release!(__D_new_new_17899_use_dense_17944, glam_args)
                __D_new_new_17899_stored_17952 = glam_nnz(_D_new_new_17899, __D_new_new_17899_nnz_count_17930, 0)
                __D_new_new_17899_stored_17953 = glam_nnz(_D_new_new_17899, __D_new_new_17899_nnz_count_17930, 1)
                __D_new_new_17899_size_17954 = glam_size(_D_new_new_17899, 0)
                __D_new_new_17899_size_17955 = glam_size(_D_new_new_17899, 1)
                __D_new_new_17899_use_dense_17944 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __D_new_new_17899_to_sparse_17956 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_new_new_17899_alt_17926, __D_new_new_17899_to_sparse_17956, __D_new_new_17899_use_dense_17944, __active_17898_alt_17907, _D_new_new_17899, _D_prev_17897, _G_stored_17937, _G_stored_17950, _active_17898, D, G, ) = kernel_28f972ca7f6043d0a4ac2c2f27a99e66(__D_new_new_17899_stored_17952, __D_new_new_17899_stored_17953, __D_new_new_17899_size_17954, __D_new_new_17899_size_17955, __D_new_new_17899_alt_17926, __active_17898_alt_17907, _D_new_new_17899, _D_prev_17897, _G_stored_17937, _G_stored_17950, _active_17898, D, G, __D_new_new_17899_use_dense_17944, __D_new_new_17899_to_sparse_17956)
                __D_new_new_17899_size_17954 = glam_release!(__D_new_new_17899_size_17954, glam_args)
                __D_new_new_17899_size_17955 = glam_release!(__D_new_new_17899_size_17955, glam_args)
                __D_new_new_17899_stored_17952 = glam_release!(__D_new_new_17899_stored_17952, glam_args)
                __D_new_new_17899_stored_17953 = glam_release!(__D_new_new_17899_stored_17953, glam_args)
                if __D_new_new_17899_to_sparse_17956[]
                    __D_new_new_17899_to_sparse_17956 = glam_release!(__D_new_new_17899_to_sparse_17956, glam_args)
                    __D_new_new_17899_alt_17926 = glam_release!(__D_new_new_17899_alt_17926, glam_args)
                    __D_new_new_17899_alt_17926 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_D_new_new_17899, 0), finch_size(_D_new_new_17899, 1), ))
                    (__D_new_new_17899_alt_17926, __D_new_new_17899_use_dense_17944, __active_17898_alt_17907, _D_new_new_17899, _D_prev_17897, _G_stored_17937, _G_stored_17950, _active_17898, D, G, ) = kernel_d98ef170aaee41739b9894c7304f0563(_D_new_new_17899, __D_new_new_17899_use_dense_17944, __active_17898_alt_17907, _D_prev_17897, _G_stored_17937, _G_stored_17950, _active_17898, D, G, __D_new_new_17899_alt_17926, finch_size(_D_new_new_17899, 0), finch_size(_D_new_new_17899, 1))
                else
                    __D_new_new_17899_to_sparse_17956 = glam_release!(__D_new_new_17899_to_sparse_17956, glam_args)
                end
            else
                __D_new_new_17899_alt_17926 = glam_release!(__D_new_new_17899_alt_17926, glam_args)
                __D_new_new_17899_alt_17926 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(__active_17898_alt_17907, 0), finch_size(G, 1), ))
                (__D_new_new_17899_alt_17926, __D_new_new_17899_use_dense_17944, __active_17898_alt_17907, _D_new_new_17899, _D_prev_17897, _G_stored_17937, _G_stored_17950, _active_17898, D, G, ) = kernel_0d7e7ac063ff41789a52b845a702b37f(__active_17898_alt_17907, G, __D_new_new_17899_use_dense_17944, _D_new_new_17899, _D_prev_17897, _G_stored_17937, _G_stored_17950, _active_17898, D, __D_new_new_17899_alt_17926, finch_size(__active_17898_alt_17907, 0), finch_size(__active_17898_alt_17907, 1), finch_size(G, 1))
            end
            __D_new_new_17899_in_dense_17929 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__D_new_new_17899_alt_17926, __D_new_new_17899_in_dense_17929, __active_17898_alt_17907, _D_new_new_17899, _D_prev_17897, _G_stored_17937, _G_stored_17950, _active_17898, D, G, ) = kernel_73cf4b3737bf4e078dcc0c2840bec003(__D_new_new_17899_use_dense_17944, __D_new_new_17899_alt_17926, __active_17898_alt_17907, _D_new_new_17899, _D_prev_17897, _G_stored_17937, _G_stored_17950, _active_17898, D, G, __D_new_new_17899_in_dense_17929)
            __D_new_new_17899_use_dense_17944 = glam_release!(__D_new_new_17899_use_dense_17944, glam_args)
        end
        if __D_new_new_17899_in_dense_17929[]
            (__D_new_new_17899_alt_17926, __D_new_new_17899_in_dense_17929, __active_17898_alt_17907, _D_new_new_17899, _D_prev_17897, _G_stored_17937, _G_stored_17950, _active_17898, D, G, ) = kernel_6b3eea50c56c45fe914cbc8db76b9347(D, _D_new_new_17899, __D_new_new_17899_alt_17926, __D_new_new_17899_in_dense_17929, __active_17898_alt_17907, _D_prev_17897, _G_stored_17937, _G_stored_17950, _active_17898, G, finch_size(D, 0), finch_size(D, 1))
            __active_17898_size_17913 = glam_size(_active_17898, 0)
            __active_17898_size_17914 = glam_size(_active_17898, 1)
            _D_stored_17915 = glam_dimension_size(D, 0)
            _D_stored_17916 = glam_dimension_size(D, 1)
            __D_new_new_17899_stored_17917 = glam_nnz(_D_new_new_17899, __D_new_new_17899_nnz_count_17930, 0)
            __D_new_new_17899_stored_17918 = glam_nnz(_D_new_new_17899, __D_new_new_17899_nnz_count_17930, 1)
            __active_17898_est_17919 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            __active_17898_use_dense_17912 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__D_new_new_17899_alt_17926, __D_new_new_17899_in_dense_17929, __active_17898_alt_17907, __active_17898_use_dense_17912, _D_new_new_17899, _D_prev_17897, _G_stored_17937, _G_stored_17950, _active_17898, D, G, ) = kernel_23e81364448749e6b7fee7af0313cf24(_D_stored_17915, _D_stored_17916, __D_new_new_17899_stored_17917, __D_new_new_17899_stored_17918, __active_17898_size_17913, __active_17898_size_17914, __D_new_new_17899_alt_17926, __D_new_new_17899_in_dense_17929, __active_17898_alt_17907, _D_new_new_17899, _D_prev_17897, _G_stored_17937, _G_stored_17950, _active_17898, D, G, __active_17898_est_17919, __active_17898_use_dense_17912)
            __D_new_new_17899_stored_17917 = glam_release!(__D_new_new_17899_stored_17917, glam_args)
            __D_new_new_17899_stored_17918 = glam_release!(__D_new_new_17899_stored_17918, glam_args)
            __active_17898_est_17919 = glam_release!(__active_17898_est_17919, glam_args)
            __active_17898_size_17913 = glam_release!(__active_17898_size_17913, glam_args)
            __active_17898_size_17914 = glam_release!(__active_17898_size_17914, glam_args)
            _D_stored_17915 = glam_release!(_D_stored_17915, glam_args)
            _D_stored_17916 = glam_release!(_D_stored_17916, glam_args)
            if __active_17898_use_dense_17912[]
                __active_17898_nnz_count_17911 = glam_release!(__active_17898_nnz_count_17911, glam_args)
                _active_17898 = glam_release!(_active_17898, glam_args)
                _active_17898 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_new_new_17899, 0), finch_size(_D_new_new_17899, 1), ))
                __active_17898_nnz_count_17911 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__D_new_new_17899_alt_17926, __D_new_new_17899_in_dense_17929, __active_17898_alt_17907, _D_new_new_17899, _D_prev_17897, _G_stored_17937, _G_stored_17950, _active_17898, D, G, __active_17898_nnz_count_17911, ) = kernel_1e795cf2c94745a88f6eb70365ba5d8d(_D_new_new_17899, _D_prev_17897, D, __D_new_new_17899_alt_17926, __D_new_new_17899_in_dense_17929, __active_17898_alt_17907, _G_stored_17937, _G_stored_17950, G, _active_17898, __active_17898_nnz_count_17911, finch_size(_D_new_new_17899, 0), finch_size(_D_new_new_17899, 1))
                __active_17898_use_dense_17912 = glam_release!(__active_17898_use_dense_17912, glam_args)
                __active_17898_stored_17920 = glam_nnz(_active_17898, __active_17898_nnz_count_17911, 0)
                __active_17898_stored_17921 = glam_nnz(_active_17898, __active_17898_nnz_count_17911, 1)
                __active_17898_size_17922 = glam_size(_active_17898, 0)
                __active_17898_size_17923 = glam_size(_active_17898, 1)
                __active_17898_use_dense_17912 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __active_17898_to_sparse_17924 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_new_new_17899_alt_17926, __D_new_new_17899_in_dense_17929, __active_17898_alt_17907, __active_17898_to_sparse_17924, __active_17898_use_dense_17912, _D_new_new_17899, _D_prev_17897, _G_stored_17937, _G_stored_17950, _active_17898, D, G, ) = kernel_43fd694a5ec54ebea52de2927d698ca9(__active_17898_stored_17920, __active_17898_stored_17921, __active_17898_size_17922, __active_17898_size_17923, __D_new_new_17899_alt_17926, __D_new_new_17899_in_dense_17929, __active_17898_alt_17907, _D_new_new_17899, _D_prev_17897, _G_stored_17937, _G_stored_17950, _active_17898, D, G, __active_17898_use_dense_17912, __active_17898_to_sparse_17924)
                __active_17898_size_17922 = glam_release!(__active_17898_size_17922, glam_args)
                __active_17898_size_17923 = glam_release!(__active_17898_size_17923, glam_args)
                __active_17898_stored_17920 = glam_release!(__active_17898_stored_17920, glam_args)
                __active_17898_stored_17921 = glam_release!(__active_17898_stored_17921, glam_args)
                if __active_17898_to_sparse_17924[]
                    __active_17898_to_sparse_17924 = glam_release!(__active_17898_to_sparse_17924, glam_args)
                    __active_17898_alt_17907 = glam_release!(__active_17898_alt_17907, glam_args)
                    __active_17898_alt_17907 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_active_17898, 0), finch_size(_active_17898, 1), ))
                    (__D_new_new_17899_alt_17926, __D_new_new_17899_in_dense_17929, __active_17898_alt_17907, __active_17898_use_dense_17912, _D_new_new_17899, _D_prev_17897, _G_stored_17937, _G_stored_17950, _active_17898, D, G, ) = kernel_50fa8cbff6d44d2fb99b77a635bf75ce(_active_17898, __D_new_new_17899_alt_17926, __D_new_new_17899_in_dense_17929, __active_17898_use_dense_17912, _D_new_new_17899, _D_prev_17897, _G_stored_17937, _G_stored_17950, D, G, __active_17898_alt_17907, finch_size(_active_17898, 0), finch_size(_active_17898, 1))
                else
                    __active_17898_to_sparse_17924 = glam_release!(__active_17898_to_sparse_17924, glam_args)
                end
            else
                __active_17898_alt_17907 = glam_release!(__active_17898_alt_17907, glam_args)
                __active_17898_alt_17907 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_D_new_new_17899, 0), finch_size(_D_new_new_17899, 1), ))
                (__D_new_new_17899_alt_17926, __D_new_new_17899_in_dense_17929, __active_17898_alt_17907, __active_17898_use_dense_17912, _D_new_new_17899, _D_prev_17897, _G_stored_17937, _G_stored_17950, _active_17898, D, G, ) = kernel_41ccca1edcb74f10b94d28b8c94d90ff(_D_new_new_17899, _D_prev_17897, D, __D_new_new_17899_alt_17926, __D_new_new_17899_in_dense_17929, __active_17898_use_dense_17912, _G_stored_17937, _G_stored_17950, _active_17898, G, __active_17898_alt_17907, finch_size(_D_new_new_17899, 0), finch_size(_D_new_new_17899, 1))
            end
        else
            (__D_new_new_17899_alt_17926, __D_new_new_17899_in_dense_17929, __active_17898_alt_17907, _D_new_new_17899, _D_prev_17897, _G_stored_17937, _G_stored_17950, _active_17898, D, G, ) = kernel_e66ff356f1a14f2c8f1e18f88cbd8e71(D, __D_new_new_17899_alt_17926, __D_new_new_17899_in_dense_17929, __active_17898_alt_17907, _D_new_new_17899, _D_prev_17897, _G_stored_17937, _G_stored_17950, _active_17898, G, finch_size(D, 0), finch_size(D, 1))
            __active_17898_size_17913 = glam_size(_active_17898, 0)
            __active_17898_size_17914 = glam_size(_active_17898, 1)
            _D_stored_17915 = glam_dimension_size(D, 0)
            _D_stored_17916 = glam_dimension_size(D, 1)
            __D_new_new_17899_stored_17917 = glam_dimension_size(__D_new_new_17899_alt_17926, 0)
            __D_new_new_17899_stored_17918 = glam_dimension_size(__D_new_new_17899_alt_17926, 1)
            __active_17898_est_17919 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            __active_17898_use_dense_17912 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__D_new_new_17899_alt_17926, __D_new_new_17899_in_dense_17929, __active_17898_alt_17907, __active_17898_use_dense_17912, _D_new_new_17899, _D_prev_17897, _G_stored_17937, _G_stored_17950, _active_17898, D, G, ) = kernel_23e81364448749e6b7fee7af0313cf24(_D_stored_17915, _D_stored_17916, __D_new_new_17899_stored_17917, __D_new_new_17899_stored_17918, __active_17898_size_17913, __active_17898_size_17914, __D_new_new_17899_alt_17926, __D_new_new_17899_in_dense_17929, __active_17898_alt_17907, _D_new_new_17899, _D_prev_17897, _G_stored_17937, _G_stored_17950, _active_17898, D, G, __active_17898_est_17919, __active_17898_use_dense_17912)
            __D_new_new_17899_stored_17917 = glam_release!(__D_new_new_17899_stored_17917, glam_args)
            __D_new_new_17899_stored_17918 = glam_release!(__D_new_new_17899_stored_17918, glam_args)
            __active_17898_est_17919 = glam_release!(__active_17898_est_17919, glam_args)
            __active_17898_size_17913 = glam_release!(__active_17898_size_17913, glam_args)
            __active_17898_size_17914 = glam_release!(__active_17898_size_17914, glam_args)
            _D_stored_17915 = glam_release!(_D_stored_17915, glam_args)
            _D_stored_17916 = glam_release!(_D_stored_17916, glam_args)
            if __active_17898_use_dense_17912[]
                __active_17898_nnz_count_17911 = glam_release!(__active_17898_nnz_count_17911, glam_args)
                _active_17898 = glam_release!(_active_17898, glam_args)
                _active_17898 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__D_new_new_17899_alt_17926, 0), finch_size(__D_new_new_17899_alt_17926, 1), ))
                __active_17898_nnz_count_17911 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__D_new_new_17899_alt_17926, __D_new_new_17899_in_dense_17929, __active_17898_alt_17907, _D_new_new_17899, _D_prev_17897, _G_stored_17937, _G_stored_17950, _active_17898, D, G, __active_17898_nnz_count_17911, ) = kernel_50075fbc754a478587e526b54c075a93(__D_new_new_17899_alt_17926, _D_prev_17897, D, __D_new_new_17899_in_dense_17929, __active_17898_alt_17907, _D_new_new_17899, _G_stored_17937, _G_stored_17950, G, _active_17898, __active_17898_nnz_count_17911, finch_size(__D_new_new_17899_alt_17926, 0), finch_size(__D_new_new_17899_alt_17926, 1))
                __active_17898_use_dense_17912 = glam_release!(__active_17898_use_dense_17912, glam_args)
                __active_17898_stored_17920 = glam_nnz(_active_17898, __active_17898_nnz_count_17911, 0)
                __active_17898_stored_17921 = glam_nnz(_active_17898, __active_17898_nnz_count_17911, 1)
                __active_17898_size_17922 = glam_size(_active_17898, 0)
                __active_17898_size_17923 = glam_size(_active_17898, 1)
                __active_17898_use_dense_17912 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __active_17898_to_sparse_17924 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_new_new_17899_alt_17926, __D_new_new_17899_in_dense_17929, __active_17898_alt_17907, __active_17898_to_sparse_17924, __active_17898_use_dense_17912, _D_new_new_17899, _D_prev_17897, _G_stored_17937, _G_stored_17950, _active_17898, D, G, ) = kernel_43fd694a5ec54ebea52de2927d698ca9(__active_17898_stored_17920, __active_17898_stored_17921, __active_17898_size_17922, __active_17898_size_17923, __D_new_new_17899_alt_17926, __D_new_new_17899_in_dense_17929, __active_17898_alt_17907, _D_new_new_17899, _D_prev_17897, _G_stored_17937, _G_stored_17950, _active_17898, D, G, __active_17898_use_dense_17912, __active_17898_to_sparse_17924)
                __active_17898_size_17922 = glam_release!(__active_17898_size_17922, glam_args)
                __active_17898_size_17923 = glam_release!(__active_17898_size_17923, glam_args)
                __active_17898_stored_17920 = glam_release!(__active_17898_stored_17920, glam_args)
                __active_17898_stored_17921 = glam_release!(__active_17898_stored_17921, glam_args)
                if __active_17898_to_sparse_17924[]
                    __active_17898_to_sparse_17924 = glam_release!(__active_17898_to_sparse_17924, glam_args)
                    __active_17898_alt_17907 = glam_release!(__active_17898_alt_17907, glam_args)
                    __active_17898_alt_17907 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_active_17898, 0), finch_size(_active_17898, 1), ))
                    (__D_new_new_17899_alt_17926, __D_new_new_17899_in_dense_17929, __active_17898_alt_17907, __active_17898_use_dense_17912, _D_new_new_17899, _D_prev_17897, _G_stored_17937, _G_stored_17950, _active_17898, D, G, ) = kernel_50fa8cbff6d44d2fb99b77a635bf75ce(_active_17898, __D_new_new_17899_alt_17926, __D_new_new_17899_in_dense_17929, __active_17898_use_dense_17912, _D_new_new_17899, _D_prev_17897, _G_stored_17937, _G_stored_17950, D, G, __active_17898_alt_17907, finch_size(_active_17898, 0), finch_size(_active_17898, 1))
                else
                    __active_17898_to_sparse_17924 = glam_release!(__active_17898_to_sparse_17924, glam_args)
                end
            else
                __active_17898_alt_17907 = glam_release!(__active_17898_alt_17907, glam_args)
                __active_17898_alt_17907 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(__D_new_new_17899_alt_17926, 0), finch_size(__D_new_new_17899_alt_17926, 1), ))
                (__D_new_new_17899_alt_17926, __D_new_new_17899_in_dense_17929, __active_17898_alt_17907, __active_17898_use_dense_17912, _D_new_new_17899, _D_prev_17897, _G_stored_17937, _G_stored_17950, _active_17898, D, G, ) = kernel_091f710019ba41ebaabd295d343d848a(__D_new_new_17899_alt_17926, _D_prev_17897, D, __D_new_new_17899_in_dense_17929, __active_17898_use_dense_17912, _D_new_new_17899, _G_stored_17937, _G_stored_17950, _active_17898, G, __active_17898_alt_17907, finch_size(__D_new_new_17899_alt_17926, 0), finch_size(__D_new_new_17899_alt_17926, 1))
            end
        end
        __active_17898_in_dense_17910 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (__D_new_new_17899_alt_17926, __D_new_new_17899_in_dense_17929, __active_17898_alt_17907, __active_17898_in_dense_17910, __active_17898_use_dense_17912, _D_new_new_17899, _D_prev_17897, _G_stored_17937, _G_stored_17950, _active_17898, D, G, ) = kernel_e4e8e7172f0146b9948ea7e587ecc309(__active_17898_use_dense_17912, __D_new_new_17899_alt_17926, __D_new_new_17899_in_dense_17929, __active_17898_alt_17907, _D_new_new_17899, _D_prev_17897, _G_stored_17937, _G_stored_17950, _active_17898, D, G, __active_17898_in_dense_17910)
        if __active_17898_use_dense_17912[]
            __active_17898_use_dense_17912 = glam_release!(__active_17898_use_dense_17912, glam_args)
            _changed_17900 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__D_new_new_17899_alt_17926, __D_new_new_17899_in_dense_17929, __active_17898_alt_17907, __active_17898_in_dense_17910, _D_new_new_17899, _D_prev_17897, _G_stored_17937, _G_stored_17950, _active_17898, _changed_17900, D, G, ) = kernel_18f1a2354e284a8686c8d05d42c38167(_active_17898, D, _D_prev_17897, __D_new_new_17899_alt_17926, __D_new_new_17899_in_dense_17929, __active_17898_alt_17907, __active_17898_in_dense_17910, _D_new_new_17899, _G_stored_17937, _G_stored_17950, G, _changed_17900, finch_size(_active_17898, 0), finch_size(_active_17898, 1))
        else
            __active_17898_use_dense_17912 = glam_release!(__active_17898_use_dense_17912, glam_args)
            _changed_17900 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__D_new_new_17899_alt_17926, __D_new_new_17899_in_dense_17929, __active_17898_alt_17907, __active_17898_in_dense_17910, _D_new_new_17899, _D_prev_17897, _G_stored_17937, _G_stored_17950, _active_17898, _changed_17900, D, G, ) = kernel_be9270ae339c43348facf0de667a1cde(__active_17898_alt_17907, D, _D_prev_17897, __D_new_new_17899_alt_17926, __D_new_new_17899_in_dense_17929, __active_17898_in_dense_17910, _D_new_new_17899, _G_stored_17937, _G_stored_17950, _active_17898, G, _changed_17900, finch_size(__active_17898_alt_17907, 0), finch_size(__active_17898_alt_17907, 1))
        end
    end
    _changed_17900 = glam_release!(_changed_17900, glam_args)
    __active_17898_in_alt_17925 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__D_new_new_17899_in_dense_17929, __active_17898_in_alt_17925, D, ) = kernel_3cdcd8d2af8a483fafe743ec4df29bec(__active_17898_in_dense_17910, __D_new_new_17899_in_dense_17929, D, __active_17898_in_alt_17925)
    __D_new_new_17899_alt_17926 = glam_release!(__D_new_new_17899_alt_17926, glam_args)
    __D_new_new_17899_nnz_count_17930 = glam_release!(__D_new_new_17899_nnz_count_17930, glam_args)
    __active_17898_alt_17907 = glam_release!(__active_17898_alt_17907, glam_args)
    __active_17898_in_dense_17910 = glam_release!(__active_17898_in_dense_17910, glam_args)
    __active_17898_nnz_count_17911 = glam_release!(__active_17898_nnz_count_17911, glam_args)
    _D_new_new_17899 = glam_release!(_D_new_new_17899, glam_args)
    _D_prev_17897 = glam_release!(_D_prev_17897, glam_args)
    _G_stored_17937 = glam_release!(_G_stored_17937, glam_args)
    _G_stored_17950 = glam_release!(_G_stored_17950, glam_args)
    _active_17898 = glam_release!(_active_17898, glam_args)
    if __active_17898_in_alt_17925[]
        __active_17898_in_alt_17925 = glam_release!(__active_17898_in_alt_17925, glam_args)
    else
        __active_17898_in_alt_17925 = glam_release!(__active_17898_in_alt_17925, glam_args)
    end
    __D_new_new_17899_in_alt_17957 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__D_new_new_17899_in_alt_17957, D, ) = kernel_3bfd96c7dc7743dbb2448054f132a234(__D_new_new_17899_in_dense_17929, D, __D_new_new_17899_in_alt_17957)
    __D_new_new_17899_in_dense_17929 = glam_release!(__D_new_new_17899_in_dense_17929, glam_args)
    if __D_new_new_17899_in_alt_17957[]
        __D_new_new_17899_in_alt_17957 = glam_release!(__D_new_new_17899_in_alt_17957, glam_args)
    else
        __D_new_new_17899_in_alt_17957 = glam_release!(__D_new_new_17899_in_alt_17957, glam_args)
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
