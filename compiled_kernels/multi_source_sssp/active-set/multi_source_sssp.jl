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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#18058 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#18057 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#18058_nnz_count#18071 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_prev#18057, #active#18058, D, D_new, G, ##active#18058_nnz_count#18071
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
    Finch.@finch_kernel function kernel_6c8a3c12b5c54aff9a9d5b144dea51d3_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8)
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

function kernel_6c8a3c12b5c54aff9a9d5b144dea51d3(v0, v1, v2, v3, v4, v5, v6, v7, v8)
    glam_s_v6 = Finch.Scalar{0, Int64}(glam_scalar_value(v6))
    glam_results = kernel_6c8a3c12b5c54aff9a9d5b144dea51d3_scalars(v0, v1, v2, v3, v4, v5, glam_s_v6, v7, v8)
    glam_scalar_store!(v6, glam_s_v6)
    return map(x -> x === glam_s_v6 ? v6 : x, glam_results)
end

# block kernel 1
# arguments: #D_new_new#18059 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#18057 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#18058 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#18060 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_new_new#18059, #D_prev#18057, #active#18058, #changed#18060, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_4cc451fe6f3f494ca10cf9e053b79206_scalars(v0,v1,v2,v3,v4,v5)
        v5[] := true
        return v0,v1,v2,v5,v3,v4
    end
end)

function kernel_4cc451fe6f3f494ca10cf9e053b79206(v0, v1, v2, v3, v4, v5)
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_results = kernel_4cc451fe6f3f494ca10cf9e053b79206_scalars(v0, v1, v2, v3, v4, glam_s_v5)
    glam_scalar_store!(v5, glam_s_v5)
    return map(x -> x === glam_s_v5 ? v5 : x, glam_results)
end

# block kernel 2
# arguments: ##active#18058_alt#18067 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#18059 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#18057 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#18058 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #changed#18060 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#18058_in_dense#18070 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#18058_alt#18067, ##active#18058_in_dense#18070, #D_new_new#18059, #D_prev#18057, #active#18058, #changed#18060, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_934580076ea34fd798cb8868116d7159_scalars(v0,v1,v2,v3,v4,v5,v6,v7)
        v7[] := true
        return v0,v7,v1,v2,v3,v4,v5,v6
    end
end)

function kernel_934580076ea34fd798cb8868116d7159(v0, v1, v2, v3, v4, v5, v6, v7)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_results = kernel_934580076ea34fd798cb8868116d7159_scalars(v0, v1, v2, v3, glam_s_v4, v5, v6, glam_s_v7)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 3
# arguments: ##D_new_new#18059_alt#18086 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#18058_alt#18067 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#18058_in_dense#18070 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#18059 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#18057 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#18058 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #changed#18060 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#18059_in_dense#18089 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#18059_alt#18086, ##D_new_new#18059_in_dense#18089, ##active#18058_alt#18067, ##active#18058_in_dense#18070, #D_new_new#18059, #D_prev#18057, #active#18058, #changed#18060, D, G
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
    Finch.@finch_kernel function kernel_338594ad93104123a9dc1de7d5d67085_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v9[] := true
        return v0,v9,v1,v2,v3,v4,v5,v6,v7,v8
    end
end)

function kernel_338594ad93104123a9dc1de7d5d67085(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_results = kernel_338594ad93104123a9dc1de7d5d67085_scalars(v0, v1, glam_s_v2, v3, v4, v5, glam_s_v6, v7, v8, glam_s_v9)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v6 ? v6 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 4
# arguments: ##active#18058_stored#18094 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#18058_stored#18095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#18096 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#18097 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#18059_size#18092 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#18059_size#18093 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#18059_alt#18086 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#18058_alt#18067 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#18059 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#18057 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#18110 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#18058 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#18059_est#18098 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#18059_use_dense#18091 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#18059_alt#18086, ##D_new_new#18059_use_dense#18091, ##active#18058_alt#18067, #D_new_new#18059, #D_prev#18057, #G_stored#18097, #G_stored#18110, #active#18058, D, G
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
    Finch.@finch_kernel function kernel_2af7e121b1fb4d6383f29509ce0d17a3_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14[] := min(((max(v0[],1) * max(min(v1[],v2[]),1)) * max(v3[],1)),(v4[] * v5[]))
        v15[] := (v14[] > (0.04 * (v4[] * v5[])))
        return v6,v15,v7,v8,v9,v3,v10,v11,v12,v13
    end
end)

function kernel_2af7e121b1fb4d6383f29509ce0d17a3(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0, Int64}(glam_scalar_value(v5))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_results = kernel_2af7e121b1fb4d6383f29509ce0d17a3_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, v8, v9, glam_s_v10, v11, v12, v13, glam_s_v14, glam_s_v15)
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
# arguments: #active#18058 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#18059_alt#18086 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#18058_alt#18067 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#18057 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#18097 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18110 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#18059 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#18059_nnz_count#18090 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_new_new#18059_alt#18086, ##active#18058_alt#18067, #D_new_new#18059, #D_prev#18057, #G_stored#18097, #G_stored#18110, #active#18058, D, G, ##D_new_new#18059_nnz_count#18090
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
    Finch.@finch_kernel function kernel_af9ef4670a0248cda49fc671f8d9b937_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13)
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

function kernel_af9ef4670a0248cda49fc671f8d9b937(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v13)
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_results = kernel_af9ef4670a0248cda49fc671f8d9b937_scalars(v0, v1, v2, v3, v4, glam_s_v5, glam_s_v6, v7, v8, glam_s_v9, v10, v11, v13)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x, glam_results)
end

# block kernel 6
# arguments: ##D_new_new#18059_stored#18099 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#18059_stored#18100 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#18059_size#18101 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#18059_size#18102 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#18059_alt#18086 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#18058_alt#18067 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#18059 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#18057 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#18097 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18110 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#18058 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#18059_use_dense#18091 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#18059_to_sparse#18103 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#18059_alt#18086, ##D_new_new#18059_to_sparse#18103, ##D_new_new#18059_use_dense#18091, ##active#18058_alt#18067, #D_new_new#18059, #D_prev#18057, #G_stored#18097, #G_stored#18110, #active#18058, D, G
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
    Finch.@finch_kernel function kernel_8c1b616f97e443f1b2da30c56296a93b_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v13[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= !(v13[])
        return v4,v14,v13,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

function kernel_8c1b616f97e443f1b2da30c56296a93b(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v13 = Finch.Scalar{false, Bool}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{false, Bool}(glam_scalar_value(v14))
    glam_results = kernel_8c1b616f97e443f1b2da30c56296a93b_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, v5, v6, v7, glam_s_v8, glam_s_v9, v10, v11, v12, glam_s_v13, glam_s_v14)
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
# arguments: #D_new_new#18059 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#18059_use_dense#18091 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#18058_alt#18067 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#18057 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#18097 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18110 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#18058 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#18059_alt#18086 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#18059_alt#18086, ##D_new_new#18059_use_dense#18091, ##active#18058_alt#18067, #D_new_new#18059, #D_prev#18057, #G_stored#18097, #G_stored#18110, #active#18058, D, G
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
    Finch.@finch_kernel function kernel_b3b632e56d6b410fa4e6816d0c967a9f_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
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

function kernel_b3b632e56d6b410fa4e6816d0c967a9f(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_results = kernel_b3b632e56d6b410fa4e6816d0c967a9f_scalars(v0, glam_s_v1, v2, v3, glam_s_v4, glam_s_v5, v6, v7, v8, v9, v10, v11)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    return map(x -> x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 8
# arguments: #active#18058 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#18059_use_dense#18091 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#18058_alt#18067 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#18059 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#18057 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#18097 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18110 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#18059_alt#18086 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#18059_alt#18086, ##D_new_new#18059_use_dense#18091, ##active#18058_alt#18067, #D_new_new#18059, #D_prev#18057, #G_stored#18097, #G_stored#18110, #active#18058, D, G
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
    Finch.@finch_kernel function kernel_9d3066542c914957a1cc3d5149ed00bf_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13)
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

function kernel_9d3066542c914957a1cc3d5149ed00bf(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v13)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_results = kernel_9d3066542c914957a1cc3d5149ed00bf_scalars(v0, v1, glam_s_v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, v11, v13)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 9
# arguments: ##D_new_new#18059_use_dense#18091 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#18059_alt#18086 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#18058_alt#18067 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#18059 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#18057 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#18097 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18110 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#18058 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#18059_in_dense#18089 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#18059_alt#18086, ##D_new_new#18059_in_dense#18089, ##active#18058_alt#18067, #D_new_new#18059, #D_prev#18057, #G_stored#18097, #G_stored#18110, #active#18058, D, G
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
    Finch.@finch_kernel function kernel_976d190c751a4ed98b36efb3cd16ebc3_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10 .= false
        v10[] <<Finch.initwrite(false)>>= v0[]
        return v1,v10,v2,v3,v4,v5,v6,v7,v8,v9
    end
end)

function kernel_976d190c751a4ed98b36efb3cd16ebc3(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_results = kernel_976d190c751a4ed98b36efb3cd16ebc3_scalars(glam_s_v0, v1, v2, v3, v4, glam_s_v5, glam_s_v6, v7, v8, v9, glam_s_v10)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 10
# arguments: ###active#18058_alt#18067_size#18107 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#18058_alt#18067_stored#18108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#18109 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#18110 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#18059_size#18105 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#18059_size#18106 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#18059_alt#18086 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#18058_alt#18067 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#18059 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#18057 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#18097 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#18058 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#18059_est#18111 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#18059_use_dense#18104 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#18059_alt#18086, ##D_new_new#18059_use_dense#18104, ##active#18058_alt#18067, #D_new_new#18059, #D_prev#18057, #G_stored#18097, #G_stored#18110, #active#18058, D, G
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
    Finch.@finch_kernel function kernel_65d91ff56d5b4b899fdb84459750165e_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14[] := min(((max(v0[],1) * max(min(v1[],v2[]),1)) * max(v3[],1)),(v4[] * v5[]))
        v15[] := (v14[] > (0.04 * (v4[] * v5[])))
        return v6,v15,v7,v8,v9,v10,v3,v11,v12,v13
    end
end)

function kernel_65d91ff56d5b4b899fdb84459750165e(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v0 = Finch.Scalar{0, Int64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0, Int64}(glam_scalar_value(v5))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_results = kernel_65d91ff56d5b4b899fdb84459750165e_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, v8, v9, glam_s_v10, v11, v12, v13, glam_s_v14, glam_s_v15)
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
# arguments: ##active#18058_alt#18067 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#18059_alt#18086 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#18057 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#18097 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18110 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#18058 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#18059 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#18059_nnz_count#18090 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_new_new#18059_alt#18086, ##active#18058_alt#18067, #D_new_new#18059, #D_prev#18057, #G_stored#18097, #G_stored#18110, #active#18058, D, G, ##D_new_new#18059_nnz_count#18090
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
    Finch.@finch_kernel function kernel_6e576d9df9ba4ee79c3f3de5be163edf_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13)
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

function kernel_6e576d9df9ba4ee79c3f3de5be163edf(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v13)
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_results = kernel_6e576d9df9ba4ee79c3f3de5be163edf_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, v7, v8, glam_s_v9, v10, v11, v13)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 12
# arguments: ##D_new_new#18059_stored#18112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#18059_stored#18113 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#18059_size#18114 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#18059_size#18115 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#18059_alt#18086 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#18058_alt#18067 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#18059 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#18057 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#18097 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18110 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#18058 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#18059_use_dense#18104 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#18059_to_sparse#18116 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#18059_alt#18086, ##D_new_new#18059_to_sparse#18116, ##D_new_new#18059_use_dense#18104, ##active#18058_alt#18067, #D_new_new#18059, #D_prev#18057, #G_stored#18097, #G_stored#18110, #active#18058, D, G
# reuses kernel_8c1b616f97e443f1b2da30c56296a93b

# block kernel 13
# arguments: #D_new_new#18059 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#18059_use_dense#18104 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#18058_alt#18067 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#18057 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#18097 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18110 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#18058 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#18059_alt#18086 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#18059_alt#18086, ##D_new_new#18059_use_dense#18104, ##active#18058_alt#18067, #D_new_new#18059, #D_prev#18057, #G_stored#18097, #G_stored#18110, #active#18058, D, G
# reuses kernel_b3b632e56d6b410fa4e6816d0c967a9f

# block kernel 14
# arguments: ##active#18058_alt#18067 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#18059_use_dense#18104 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#18059 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#18057 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#18097 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18110 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#18058 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#18059_alt#18086 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#18059_alt#18086, ##D_new_new#18059_use_dense#18104, ##active#18058_alt#18067, #D_new_new#18059, #D_prev#18057, #G_stored#18097, #G_stored#18110, #active#18058, D, G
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
    Finch.@finch_kernel function kernel_2c8cce1590024ea2bf820a9f68d8a303_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13)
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

function kernel_2c8cce1590024ea2bf820a9f68d8a303(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v13)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_results = kernel_2c8cce1590024ea2bf820a9f68d8a303_scalars(v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, v7, v8, v9, v10, v11, v13)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    return map(x -> x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 15
# arguments: ##D_new_new#18059_use_dense#18104 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#18059_alt#18086 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#18058_alt#18067 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#18059 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#18057 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#18097 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18110 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#18058 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#18059_in_dense#18089 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#18059_alt#18086, ##D_new_new#18059_in_dense#18089, ##active#18058_alt#18067, #D_new_new#18059, #D_prev#18057, #G_stored#18097, #G_stored#18110, #active#18058, D, G
# reuses kernel_976d190c751a4ed98b36efb3cd16ebc3

# block kernel 16
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#18059 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#18059_alt#18086 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#18059_in_dense#18089 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#18058_alt#18067 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#18057 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#18097 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18110 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#18058 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#18059_alt#18086, ##D_new_new#18059_in_dense#18089, ##active#18058_alt#18067, #D_new_new#18059, #D_prev#18057, #G_stored#18097, #G_stored#18110, #active#18058, D, G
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
    Finch.@finch_kernel function kernel_5633ef7f137949159278ec41d336637f_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        for v24 = 1:v10
            for v25 = 1:v11
                v0[v25,v24] <<min>>= v1[v25,v24]
            end
        end
        return v2,v3,v4,v1,v5,v6,v7,v8,v0,v9
    end
end)

function kernel_5633ef7f137949159278ec41d336637f(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_results = kernel_5633ef7f137949159278ec41d336637f_scalars(v0, v1, v2, glam_s_v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, v11)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 17
# arguments: #D_stored#18075 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_stored#18076 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#18059_stored#18077 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#18059_stored#18078 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#18058_size#18073 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#18058_size#18074 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#18059_alt#18086 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#18059_in_dense#18089 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#18058_alt#18067 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#18059 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#18057 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#18097 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18110 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#18058 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#18058_est#18079 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#18058_use_dense#18072 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#18059_alt#18086, ##D_new_new#18059_in_dense#18089, ##active#18058_alt#18067, ##active#18058_use_dense#18072, #D_new_new#18059, #D_prev#18057, #G_stored#18097, #G_stored#18110, #active#18058, D, G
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
    Finch.@finch_kernel function kernel_43c6079ad9034223bd060956dd4981b8_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16[] := min(min((v0[] * v1[]),(v2[] * v3[])),(v4[] * v5[]))
        v17[] := (v16[] > (0.04 * (v4[] * v5[])))
        return v6,v7,v8,v17,v9,v10,v11,v12,v13,v14,v15
    end
end)

function kernel_43c6079ad9034223bd060956dd4981b8(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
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
    glam_results = kernel_43c6079ad9034223bd060956dd4981b8_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, v8, v9, v10, glam_s_v11, glam_s_v12, v13, v14, v15, glam_s_v16, glam_s_v17)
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
# arguments: #D_new_new#18059 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#18057 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#18059_alt#18086 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#18059_in_dense#18089 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#18058_alt#18067 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#18097 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18110 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#18058 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#18058_nnz_count#18071 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_new_new#18059_alt#18086, ##D_new_new#18059_in_dense#18089, ##active#18058_alt#18067, #D_new_new#18059, #D_prev#18057, #G_stored#18097, #G_stored#18110, #active#18058, D, G, ##active#18058_nnz_count#18071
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
    Finch.@finch_kernel function kernel_5f7b60d7d14a41878447292fc016a4e3_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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

function kernel_5f7b60d7d14a41878447292fc016a4e3(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_results = kernel_5f7b60d7d14a41878447292fc016a4e3_scalars(v0, v1, v2, v3, glam_s_v4, v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10, v11, v12)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 19
# arguments: ##active#18058_stored#18080 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#18058_stored#18081 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#18058_size#18082 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#18058_size#18083 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#18059_alt#18086 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#18059_in_dense#18089 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#18058_alt#18067 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#18059 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#18057 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#18097 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18110 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#18058 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#18058_use_dense#18072 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#18058_to_sparse#18084 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#18059_alt#18086, ##D_new_new#18059_in_dense#18089, ##active#18058_alt#18067, ##active#18058_to_sparse#18084, ##active#18058_use_dense#18072, #D_new_new#18059, #D_prev#18057, #G_stored#18097, #G_stored#18110, #active#18058, D, G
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
    Finch.@finch_kernel function kernel_102a896724064efd9f6f8db8e232643e_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= !(v14[])
        return v4,v5,v6,v15,v14,v7,v8,v9,v10,v11,v12,v13
    end
end)

function kernel_102a896724064efd9f6f8db8e232643e(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v14 = Finch.Scalar{false, Bool}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_results = kernel_102a896724064efd9f6f8db8e232643e_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, glam_s_v5, v6, v7, v8, glam_s_v9, glam_s_v10, v11, v12, v13, glam_s_v14, glam_s_v15)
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
# arguments: #active#18058 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#18059_alt#18086 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#18059_in_dense#18089 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#18058_use_dense#18072 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#18059 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#18057 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#18097 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18110 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#18058_alt#18067 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#18059_alt#18086, ##D_new_new#18059_in_dense#18089, ##active#18058_alt#18067, ##active#18058_use_dense#18072, #D_new_new#18059, #D_prev#18057, #G_stored#18097, #G_stored#18110, #active#18058, D, G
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
    Finch.@finch_kernel function kernel_565a99494d6d4381b57afd37829569e9_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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

function kernel_565a99494d6d4381b57afd37829569e9(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_results = kernel_565a99494d6d4381b57afd37829569e9_scalars(v0, v1, glam_s_v2, glam_s_v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, v11, v12)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 21
# arguments: #D_new_new#18059 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#18057 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#18059_alt#18086 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#18059_in_dense#18089 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#18058_use_dense#18072 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#18097 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18110 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#18058 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#18058_alt#18067 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#18059_alt#18086, ##D_new_new#18059_in_dense#18089, ##active#18058_alt#18067, ##active#18058_use_dense#18072, #D_new_new#18059, #D_prev#18057, #G_stored#18097, #G_stored#18110, #active#18058, D, G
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
    Finch.@finch_kernel function kernel_40a27836417547bd96083810aca1aa85_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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

function kernel_40a27836417547bd96083810aca1aa85(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_results = kernel_40a27836417547bd96083810aca1aa85_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, v10, v11, v12)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 22
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#18059_alt#18086 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#18059_in_dense#18089 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#18058_alt#18067 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#18059 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#18057 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#18097 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18110 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#18058 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#18059_alt#18086, ##D_new_new#18059_in_dense#18089, ##active#18058_alt#18067, #D_new_new#18059, #D_prev#18057, #G_stored#18097, #G_stored#18110, #active#18058, D, G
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
    Finch.@finch_kernel function kernel_94334d8ebcf64863aecad52f96133789_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        for v24 = 1:v10
            for v25 = 1:v11
                v0[v25,v24] <<min>>= v1[v25,v24]
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v0,v9
    end
end)

function kernel_94334d8ebcf64863aecad52f96133789(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_results = kernel_94334d8ebcf64863aecad52f96133789_scalars(v0, v1, glam_s_v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, v11)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 23
# arguments: #D_stored#18075 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_stored#18076 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#18059_stored#18077 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#18059_stored#18078 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#18058_size#18073 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#18058_size#18074 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#18059_alt#18086 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#18059_in_dense#18089 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#18058_alt#18067 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#18059 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#18057 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#18097 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18110 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#18058 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#18058_est#18079 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#18058_use_dense#18072 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#18059_alt#18086, ##D_new_new#18059_in_dense#18089, ##active#18058_alt#18067, ##active#18058_use_dense#18072, #D_new_new#18059, #D_prev#18057, #G_stored#18097, #G_stored#18110, #active#18058, D, G
# reuses kernel_43c6079ad9034223bd060956dd4981b8

# block kernel 24
# arguments: ##D_new_new#18059_alt#18086 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#18057 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#18059_in_dense#18089 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#18058_alt#18067 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#18059 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#18097 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18110 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#18058 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#18058_nnz_count#18071 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_new_new#18059_alt#18086, ##D_new_new#18059_in_dense#18089, ##active#18058_alt#18067, #D_new_new#18059, #D_prev#18057, #G_stored#18097, #G_stored#18110, #active#18058, D, G, ##active#18058_nnz_count#18071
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
    Finch.@finch_kernel function kernel_322a612b35cb41bb930302f589036157_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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

function kernel_322a612b35cb41bb930302f589036157(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_results = kernel_322a612b35cb41bb930302f589036157_scalars(v0, v1, v2, glam_s_v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10, v11, v12)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 25
# arguments: ##active#18058_stored#18080 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#18058_stored#18081 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#18058_size#18082 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#18058_size#18083 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#18059_alt#18086 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#18059_in_dense#18089 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#18058_alt#18067 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#18059 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#18057 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#18097 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18110 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#18058 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#18058_use_dense#18072 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#18058_to_sparse#18084 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#18059_alt#18086, ##D_new_new#18059_in_dense#18089, ##active#18058_alt#18067, ##active#18058_to_sparse#18084, ##active#18058_use_dense#18072, #D_new_new#18059, #D_prev#18057, #G_stored#18097, #G_stored#18110, #active#18058, D, G
# reuses kernel_102a896724064efd9f6f8db8e232643e

# block kernel 26
# arguments: #active#18058 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#18059_alt#18086 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#18059_in_dense#18089 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#18058_use_dense#18072 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#18059 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#18057 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#18097 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18110 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#18058_alt#18067 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#18059_alt#18086, ##D_new_new#18059_in_dense#18089, ##active#18058_alt#18067, ##active#18058_use_dense#18072, #D_new_new#18059, #D_prev#18057, #G_stored#18097, #G_stored#18110, #active#18058, D, G
# reuses kernel_565a99494d6d4381b57afd37829569e9

# block kernel 27
# arguments: ##D_new_new#18059_alt#18086 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#18057 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#18059_in_dense#18089 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#18058_use_dense#18072 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#18059 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#18097 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18110 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#18058 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#18058_alt#18067 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#18059_alt#18086, ##D_new_new#18059_in_dense#18089, ##active#18058_alt#18067, ##active#18058_use_dense#18072, #D_new_new#18059, #D_prev#18057, #G_stored#18097, #G_stored#18110, #active#18058, D, G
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
    Finch.@finch_kernel function kernel_820d06f7ff7e4ab0ba9ba446e47f5ed5_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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

function kernel_820d06f7ff7e4ab0ba9ba446e47f5ed5(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_results = kernel_820d06f7ff7e4ab0ba9ba446e47f5ed5_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, v11, v12)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 28
# arguments: ##active#18058_use_dense#18072 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#18059_alt#18086 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#18059_in_dense#18089 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#18058_alt#18067 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#18059 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#18057 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#18097 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18110 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#18058 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#18058_in_dense#18070 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#18059_alt#18086, ##D_new_new#18059_in_dense#18089, ##active#18058_alt#18067, ##active#18058_in_dense#18070, ##active#18058_use_dense#18072, #D_new_new#18059, #D_prev#18057, #G_stored#18097, #G_stored#18110, #active#18058, D, G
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
    Finch.@finch_kernel function kernel_59d828fe0c5f405fa758eb6f8c4e4c36_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v11,v0,v4,v5,v6,v7,v8,v9,v10
    end
end)

function kernel_59d828fe0c5f405fa758eb6f8c4e4c36(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_results = kernel_59d828fe0c5f405fa758eb6f8c4e4c36_scalars(glam_s_v0, v1, glam_s_v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, glam_s_v11)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 29
# arguments: #active#18058 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#18057 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#18059_alt#18086 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#18059_in_dense#18089 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#18058_alt#18067 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#18058_in_dense#18070 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#18059 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#18097 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18110 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#18060 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#18059_alt#18086, ##D_new_new#18059_in_dense#18089, ##active#18058_alt#18067, ##active#18058_in_dense#18070, #D_new_new#18059, #D_prev#18057, #G_stored#18097, #G_stored#18110, #active#18058, #changed#18060, D, G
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
    Finch.@finch_kernel function kernel_eca74768c28641e1844ba5f11a1edbd7_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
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

function kernel_eca74768c28641e1844ba5f11a1edbd7(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_results = kernel_eca74768c28641e1844ba5f11a1edbd7_scalars(v0, v1, v2, v3, glam_s_v4, v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, v10, glam_s_v11, v12, v13)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 30
# arguments: ##active#18058_alt#18067 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#18057 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#18059_alt#18086 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#18059_in_dense#18089 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#18058_in_dense#18070 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#18059 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#18097 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18110 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#18058 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#18060 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#18059_alt#18086, ##D_new_new#18059_in_dense#18089, ##active#18058_alt#18067, ##active#18058_in_dense#18070, #D_new_new#18059, #D_prev#18057, #G_stored#18097, #G_stored#18110, #active#18058, #changed#18060, D, G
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
    Finch.@finch_kernel function kernel_d3495c1a1885443aa71e5394191db556_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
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

function kernel_d3495c1a1885443aa71e5394191db556(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_results = kernel_d3495c1a1885443aa71e5394191db556_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, v9, v10, glam_s_v11, v12, v13)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 31
# arguments: ##active#18058_in_dense#18070 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#18059_in_dense#18089 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#18058_in_alt#18085 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#18059_in_dense#18089, ##active#18058_in_alt#18085, D
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Scalar{false, Bool}(false)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_7e46239a40264e1ca839019e875dd0ea_scalars(v0,v1,v2,v3)
        v3 .= false
        v3[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v3,v2
    end
end)

function kernel_7e46239a40264e1ca839019e875dd0ea(v0, v1, v2, v3)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_results = kernel_7e46239a40264e1ca839019e875dd0ea_scalars(glam_s_v0, glam_s_v1, v2, glam_s_v3)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    return map(x -> x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 32
# arguments: ##D_new_new#18059_in_dense#18089 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#18059_in_alt#18117 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#18059_in_alt#18117, D
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_ef7ffea66da240839f416ab293975134_scalars(v0,v1,v2)
        v2 .= false
        v2[] <<Finch.initwrite(false)>>= !(v0[])
        return v2,v1
    end
end)

function kernel_ef7ffea66da240839f416ab293975134(v0, v1, v2)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_results = kernel_ef7ffea66da240839f416ab293975134_scalars(glam_s_v0, v1, glam_s_v2)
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
    local nS0, nG0, D_new, D, _active_18058, _D_prev_18057, __active_18058_nnz_count_18071, _init_arg_18065, _init_arg_18066, _D_new_new_18059, __D_new_new_18059_nnz_count_18090, _changed_18060, _init_arg_18068, _init_arg_18069, __active_18058_alt_18067, __active_18058_in_dense_18070, _init_arg_18087, _init_arg_18088, __D_new_new_18059_alt_18086, __D_new_new_18059_in_dense_18089, _G_stored_18097, _G_stored_18110, __D_new_new_18059_size_18092, __D_new_new_18059_size_18093, __active_18058_stored_18094, __active_18058_stored_18095, _G_size_18096, __D_new_new_18059_est_18098, __D_new_new_18059_use_dense_18091, __D_new_new_18059_stored_18099, __D_new_new_18059_stored_18100, __D_new_new_18059_size_18101, __D_new_new_18059_size_18102, __D_new_new_18059_to_sparse_18103, __D_new_new_18059_size_18105, __D_new_new_18059_size_18106, ___active_18058_alt_18067_size_18107, ___active_18058_alt_18067_stored_18108, _G_size_18109, __D_new_new_18059_est_18111, __D_new_new_18059_use_dense_18104, __D_new_new_18059_stored_18112, __D_new_new_18059_stored_18113, __D_new_new_18059_size_18114, __D_new_new_18059_size_18115, __D_new_new_18059_to_sparse_18116, __active_18058_size_18073, __active_18058_size_18074, _D_stored_18075, _D_stored_18076, __D_new_new_18059_stored_18077, __D_new_new_18059_stored_18078, __active_18058_est_18079, __active_18058_use_dense_18072, __active_18058_stored_18080, __active_18058_stored_18081, __active_18058_size_18082, __active_18058_size_18083, __active_18058_to_sparse_18084, __active_18058_in_alt_18085, __D_new_new_18059_in_alt_18117
    glam_args = (G, S, )
    nS0 = glam_size(S, 0)
    nG0 = glam_size(G, 0)
    D_new = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(nS0[]) * Int(nG0[]))), Int(nG0[])), Int(nS0[])))
    nG0 = glam_release!(nG0, glam_args)
    nS0 = glam_release!(nS0, glam_args)
    D = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(S, 0), finch_size(S, 1), ))
    _active_18058 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(S, 0), finch_size(S, 1), ))
    _D_prev_18057 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(S, 0), finch_size(S, 1), ))
    __active_18058_nnz_count_18071 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    (_D_prev_18057, _active_18058, D, D_new, G, __active_18058_nnz_count_18071, ) = kernel_6c8a3c12b5c54aff9a9d5b144dea51d3(S, D_new, G, D, _active_18058, _D_prev_18057, __active_18058_nnz_count_18071, finch_size(S, 0), finch_size(S, 1))
    _init_arg_18065 = glam_size(D_new, 0)
    _init_arg_18066 = glam_size(D_new, 1)
    D_new = glam_release!(D_new, glam_args)
    _D_new_new_18059 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_18065[]) * Int(_init_arg_18066[]))), Int(_init_arg_18066[])), Int(_init_arg_18065[])))
    _init_arg_18065 = glam_release!(_init_arg_18065, glam_args)
    _init_arg_18066 = glam_release!(_init_arg_18066, glam_args)
    __D_new_new_18059_nnz_count_18090 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    _changed_18060 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_D_new_new_18059, _D_prev_18057, _active_18058, _changed_18060, D, G, ) = kernel_4cc451fe6f3f494ca10cf9e053b79206(_D_new_new_18059, _D_prev_18057, _active_18058, D, G, _changed_18060)
    _init_arg_18068 = glam_size(_active_18058, 0)
    _init_arg_18069 = glam_size(_active_18058, 1)
    __active_18058_alt_18067 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_18068[]) * Int(_init_arg_18069[]))), Int(_init_arg_18069[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_18068[]) + 1)), zeros(Bool, Int(_init_arg_18068[]) * Int(_init_arg_18069[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_18068[])))
    _init_arg_18068 = glam_release!(_init_arg_18068, glam_args)
    _init_arg_18069 = glam_release!(_init_arg_18069, glam_args)
    __active_18058_in_dense_18070 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__active_18058_alt_18067, __active_18058_in_dense_18070, _D_new_new_18059, _D_prev_18057, _active_18058, _changed_18060, D, G, ) = kernel_934580076ea34fd798cb8868116d7159(__active_18058_alt_18067, _D_new_new_18059, _D_prev_18057, _active_18058, _changed_18060, D, G, __active_18058_in_dense_18070)
    _init_arg_18087 = glam_size(_D_new_new_18059, 0)
    _init_arg_18088 = glam_size(_D_new_new_18059, 1)
    __D_new_new_18059_alt_18086 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_18087[]) * Int(_init_arg_18088[]))), Int(_init_arg_18088[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_18087[]) + 1)), zeros(Bool, Int(_init_arg_18087[]) * Int(_init_arg_18088[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_18087[])))
    _init_arg_18087 = glam_release!(_init_arg_18087, glam_args)
    _init_arg_18088 = glam_release!(_init_arg_18088, glam_args)
    __D_new_new_18059_in_dense_18089 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__D_new_new_18059_alt_18086, __D_new_new_18059_in_dense_18089, __active_18058_alt_18067, __active_18058_in_dense_18070, _D_new_new_18059, _D_prev_18057, _active_18058, _changed_18060, D, G, ) = kernel_338594ad93104123a9dc1de7d5d67085(__D_new_new_18059_alt_18086, __active_18058_alt_18067, __active_18058_in_dense_18070, _D_new_new_18059, _D_prev_18057, _active_18058, _changed_18060, D, G, __D_new_new_18059_in_dense_18089)
    _G_stored_18097 = glam_dimension_size(G, 1)
    _G_stored_18110 = glam_dimension_size(G, 1)
    while _changed_18060[]
        _changed_18060 = glam_release!(_changed_18060, glam_args)
        __D_new_new_18059_in_dense_18089 = glam_release!(__D_new_new_18059_in_dense_18089, glam_args)
        if __active_18058_in_dense_18070[]
            __active_18058_in_dense_18070 = glam_release!(__active_18058_in_dense_18070, glam_args)
            __D_new_new_18059_size_18092 = glam_size(_D_new_new_18059, 0)
            __D_new_new_18059_size_18093 = glam_size(_D_new_new_18059, 1)
            __active_18058_stored_18094 = glam_nnz(_active_18058, __active_18058_nnz_count_18071, 0)
            __active_18058_stored_18095 = glam_nnz(_active_18058, __active_18058_nnz_count_18071, 1)
            _G_size_18096 = glam_size(G, 0)
            __D_new_new_18059_est_18098 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            __D_new_new_18059_use_dense_18091 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__D_new_new_18059_alt_18086, __D_new_new_18059_use_dense_18091, __active_18058_alt_18067, _D_new_new_18059, _D_prev_18057, _G_stored_18097, _G_stored_18110, _active_18058, D, G, ) = kernel_2af7e121b1fb4d6383f29509ce0d17a3(__active_18058_stored_18094, __active_18058_stored_18095, _G_size_18096, _G_stored_18097, __D_new_new_18059_size_18092, __D_new_new_18059_size_18093, __D_new_new_18059_alt_18086, __active_18058_alt_18067, _D_new_new_18059, _D_prev_18057, _G_stored_18110, _active_18058, D, G, __D_new_new_18059_est_18098, __D_new_new_18059_use_dense_18091)
            __D_new_new_18059_est_18098 = glam_release!(__D_new_new_18059_est_18098, glam_args)
            __D_new_new_18059_size_18092 = glam_release!(__D_new_new_18059_size_18092, glam_args)
            __D_new_new_18059_size_18093 = glam_release!(__D_new_new_18059_size_18093, glam_args)
            __active_18058_stored_18094 = glam_release!(__active_18058_stored_18094, glam_args)
            __active_18058_stored_18095 = glam_release!(__active_18058_stored_18095, glam_args)
            _G_size_18096 = glam_release!(_G_size_18096, glam_args)
            if __D_new_new_18059_use_dense_18091[]
                __D_new_new_18059_nnz_count_18090 = glam_release!(__D_new_new_18059_nnz_count_18090, glam_args)
                _D_new_new_18059 = glam_release!(_D_new_new_18059, glam_args)
                _D_new_new_18059 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_active_18058, 0), finch_size(G, 1), ))
                __D_new_new_18059_nnz_count_18090 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__D_new_new_18059_alt_18086, __active_18058_alt_18067, _D_new_new_18059, _D_prev_18057, _G_stored_18097, _G_stored_18110, _active_18058, D, G, __D_new_new_18059_nnz_count_18090, ) = kernel_af9ef4670a0248cda49fc671f8d9b937(_active_18058, G, __D_new_new_18059_alt_18086, __active_18058_alt_18067, _D_prev_18057, _G_stored_18097, _G_stored_18110, D, _D_new_new_18059, __D_new_new_18059_nnz_count_18090, finch_size(_active_18058, 0), finch_size(_active_18058, 1), finch_size(G, 1))
                __D_new_new_18059_use_dense_18091 = glam_release!(__D_new_new_18059_use_dense_18091, glam_args)
                __D_new_new_18059_stored_18099 = glam_nnz(_D_new_new_18059, __D_new_new_18059_nnz_count_18090, 0)
                __D_new_new_18059_stored_18100 = glam_nnz(_D_new_new_18059, __D_new_new_18059_nnz_count_18090, 1)
                __D_new_new_18059_size_18101 = glam_size(_D_new_new_18059, 0)
                __D_new_new_18059_size_18102 = glam_size(_D_new_new_18059, 1)
                __D_new_new_18059_use_dense_18091 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __D_new_new_18059_to_sparse_18103 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_new_new_18059_alt_18086, __D_new_new_18059_to_sparse_18103, __D_new_new_18059_use_dense_18091, __active_18058_alt_18067, _D_new_new_18059, _D_prev_18057, _G_stored_18097, _G_stored_18110, _active_18058, D, G, ) = kernel_8c1b616f97e443f1b2da30c56296a93b(__D_new_new_18059_stored_18099, __D_new_new_18059_stored_18100, __D_new_new_18059_size_18101, __D_new_new_18059_size_18102, __D_new_new_18059_alt_18086, __active_18058_alt_18067, _D_new_new_18059, _D_prev_18057, _G_stored_18097, _G_stored_18110, _active_18058, D, G, __D_new_new_18059_use_dense_18091, __D_new_new_18059_to_sparse_18103)
                __D_new_new_18059_size_18101 = glam_release!(__D_new_new_18059_size_18101, glam_args)
                __D_new_new_18059_size_18102 = glam_release!(__D_new_new_18059_size_18102, glam_args)
                __D_new_new_18059_stored_18099 = glam_release!(__D_new_new_18059_stored_18099, glam_args)
                __D_new_new_18059_stored_18100 = glam_release!(__D_new_new_18059_stored_18100, glam_args)
                if __D_new_new_18059_to_sparse_18103[]
                    __D_new_new_18059_to_sparse_18103 = glam_release!(__D_new_new_18059_to_sparse_18103, glam_args)
                    __D_new_new_18059_alt_18086 = glam_release!(__D_new_new_18059_alt_18086, glam_args)
                    __D_new_new_18059_alt_18086 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_D_new_new_18059, 0), finch_size(_D_new_new_18059, 1), ))
                    (__D_new_new_18059_alt_18086, __D_new_new_18059_use_dense_18091, __active_18058_alt_18067, _D_new_new_18059, _D_prev_18057, _G_stored_18097, _G_stored_18110, _active_18058, D, G, ) = kernel_b3b632e56d6b410fa4e6816d0c967a9f(_D_new_new_18059, __D_new_new_18059_use_dense_18091, __active_18058_alt_18067, _D_prev_18057, _G_stored_18097, _G_stored_18110, _active_18058, D, G, __D_new_new_18059_alt_18086, finch_size(_D_new_new_18059, 0), finch_size(_D_new_new_18059, 1))
                else
                    __D_new_new_18059_to_sparse_18103 = glam_release!(__D_new_new_18059_to_sparse_18103, glam_args)
                end
            else
                __D_new_new_18059_alt_18086 = glam_release!(__D_new_new_18059_alt_18086, glam_args)
                __D_new_new_18059_alt_18086 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_active_18058, 0), finch_size(G, 1), ))
                (__D_new_new_18059_alt_18086, __D_new_new_18059_use_dense_18091, __active_18058_alt_18067, _D_new_new_18059, _D_prev_18057, _G_stored_18097, _G_stored_18110, _active_18058, D, G, ) = kernel_9d3066542c914957a1cc3d5149ed00bf(_active_18058, G, __D_new_new_18059_use_dense_18091, __active_18058_alt_18067, _D_new_new_18059, _D_prev_18057, _G_stored_18097, _G_stored_18110, D, __D_new_new_18059_alt_18086, finch_size(_active_18058, 0), finch_size(_active_18058, 1), finch_size(G, 1))
            end
            __D_new_new_18059_in_dense_18089 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__D_new_new_18059_alt_18086, __D_new_new_18059_in_dense_18089, __active_18058_alt_18067, _D_new_new_18059, _D_prev_18057, _G_stored_18097, _G_stored_18110, _active_18058, D, G, ) = kernel_976d190c751a4ed98b36efb3cd16ebc3(__D_new_new_18059_use_dense_18091, __D_new_new_18059_alt_18086, __active_18058_alt_18067, _D_new_new_18059, _D_prev_18057, _G_stored_18097, _G_stored_18110, _active_18058, D, G, __D_new_new_18059_in_dense_18089)
            __D_new_new_18059_use_dense_18091 = glam_release!(__D_new_new_18059_use_dense_18091, glam_args)
        else
            __active_18058_in_dense_18070 = glam_release!(__active_18058_in_dense_18070, glam_args)
            __D_new_new_18059_size_18105 = glam_size(_D_new_new_18059, 0)
            __D_new_new_18059_size_18106 = glam_size(_D_new_new_18059, 1)
            ___active_18058_alt_18067_size_18107 = glam_size(__active_18058_alt_18067, 0)
            ___active_18058_alt_18067_stored_18108 = glam_dimension_size(__active_18058_alt_18067, 1)
            _G_size_18109 = glam_size(G, 0)
            __D_new_new_18059_est_18111 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            __D_new_new_18059_use_dense_18104 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__D_new_new_18059_alt_18086, __D_new_new_18059_use_dense_18104, __active_18058_alt_18067, _D_new_new_18059, _D_prev_18057, _G_stored_18097, _G_stored_18110, _active_18058, D, G, ) = kernel_65d91ff56d5b4b899fdb84459750165e(___active_18058_alt_18067_size_18107, ___active_18058_alt_18067_stored_18108, _G_size_18109, _G_stored_18110, __D_new_new_18059_size_18105, __D_new_new_18059_size_18106, __D_new_new_18059_alt_18086, __active_18058_alt_18067, _D_new_new_18059, _D_prev_18057, _G_stored_18097, _active_18058, D, G, __D_new_new_18059_est_18111, __D_new_new_18059_use_dense_18104)
            ___active_18058_alt_18067_size_18107 = glam_release!(___active_18058_alt_18067_size_18107, glam_args)
            ___active_18058_alt_18067_stored_18108 = glam_release!(___active_18058_alt_18067_stored_18108, glam_args)
            __D_new_new_18059_est_18111 = glam_release!(__D_new_new_18059_est_18111, glam_args)
            __D_new_new_18059_size_18105 = glam_release!(__D_new_new_18059_size_18105, glam_args)
            __D_new_new_18059_size_18106 = glam_release!(__D_new_new_18059_size_18106, glam_args)
            _G_size_18109 = glam_release!(_G_size_18109, glam_args)
            if __D_new_new_18059_use_dense_18104[]
                __D_new_new_18059_nnz_count_18090 = glam_release!(__D_new_new_18059_nnz_count_18090, glam_args)
                _D_new_new_18059 = glam_release!(_D_new_new_18059, glam_args)
                _D_new_new_18059 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_18058_alt_18067, 0), finch_size(G, 1), ))
                __D_new_new_18059_nnz_count_18090 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__D_new_new_18059_alt_18086, __active_18058_alt_18067, _D_new_new_18059, _D_prev_18057, _G_stored_18097, _G_stored_18110, _active_18058, D, G, __D_new_new_18059_nnz_count_18090, ) = kernel_6e576d9df9ba4ee79c3f3de5be163edf(__active_18058_alt_18067, G, __D_new_new_18059_alt_18086, _D_prev_18057, _G_stored_18097, _G_stored_18110, _active_18058, D, _D_new_new_18059, __D_new_new_18059_nnz_count_18090, finch_size(__active_18058_alt_18067, 0), finch_size(__active_18058_alt_18067, 1), finch_size(G, 1))
                __D_new_new_18059_use_dense_18104 = glam_release!(__D_new_new_18059_use_dense_18104, glam_args)
                __D_new_new_18059_stored_18112 = glam_nnz(_D_new_new_18059, __D_new_new_18059_nnz_count_18090, 0)
                __D_new_new_18059_stored_18113 = glam_nnz(_D_new_new_18059, __D_new_new_18059_nnz_count_18090, 1)
                __D_new_new_18059_size_18114 = glam_size(_D_new_new_18059, 0)
                __D_new_new_18059_size_18115 = glam_size(_D_new_new_18059, 1)
                __D_new_new_18059_use_dense_18104 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __D_new_new_18059_to_sparse_18116 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_new_new_18059_alt_18086, __D_new_new_18059_to_sparse_18116, __D_new_new_18059_use_dense_18104, __active_18058_alt_18067, _D_new_new_18059, _D_prev_18057, _G_stored_18097, _G_stored_18110, _active_18058, D, G, ) = kernel_8c1b616f97e443f1b2da30c56296a93b(__D_new_new_18059_stored_18112, __D_new_new_18059_stored_18113, __D_new_new_18059_size_18114, __D_new_new_18059_size_18115, __D_new_new_18059_alt_18086, __active_18058_alt_18067, _D_new_new_18059, _D_prev_18057, _G_stored_18097, _G_stored_18110, _active_18058, D, G, __D_new_new_18059_use_dense_18104, __D_new_new_18059_to_sparse_18116)
                __D_new_new_18059_size_18114 = glam_release!(__D_new_new_18059_size_18114, glam_args)
                __D_new_new_18059_size_18115 = glam_release!(__D_new_new_18059_size_18115, glam_args)
                __D_new_new_18059_stored_18112 = glam_release!(__D_new_new_18059_stored_18112, glam_args)
                __D_new_new_18059_stored_18113 = glam_release!(__D_new_new_18059_stored_18113, glam_args)
                if __D_new_new_18059_to_sparse_18116[]
                    __D_new_new_18059_to_sparse_18116 = glam_release!(__D_new_new_18059_to_sparse_18116, glam_args)
                    __D_new_new_18059_alt_18086 = glam_release!(__D_new_new_18059_alt_18086, glam_args)
                    __D_new_new_18059_alt_18086 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_D_new_new_18059, 0), finch_size(_D_new_new_18059, 1), ))
                    (__D_new_new_18059_alt_18086, __D_new_new_18059_use_dense_18104, __active_18058_alt_18067, _D_new_new_18059, _D_prev_18057, _G_stored_18097, _G_stored_18110, _active_18058, D, G, ) = kernel_b3b632e56d6b410fa4e6816d0c967a9f(_D_new_new_18059, __D_new_new_18059_use_dense_18104, __active_18058_alt_18067, _D_prev_18057, _G_stored_18097, _G_stored_18110, _active_18058, D, G, __D_new_new_18059_alt_18086, finch_size(_D_new_new_18059, 0), finch_size(_D_new_new_18059, 1))
                else
                    __D_new_new_18059_to_sparse_18116 = glam_release!(__D_new_new_18059_to_sparse_18116, glam_args)
                end
            else
                __D_new_new_18059_alt_18086 = glam_release!(__D_new_new_18059_alt_18086, glam_args)
                __D_new_new_18059_alt_18086 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(__active_18058_alt_18067, 0), finch_size(G, 1), ))
                (__D_new_new_18059_alt_18086, __D_new_new_18059_use_dense_18104, __active_18058_alt_18067, _D_new_new_18059, _D_prev_18057, _G_stored_18097, _G_stored_18110, _active_18058, D, G, ) = kernel_2c8cce1590024ea2bf820a9f68d8a303(__active_18058_alt_18067, G, __D_new_new_18059_use_dense_18104, _D_new_new_18059, _D_prev_18057, _G_stored_18097, _G_stored_18110, _active_18058, D, __D_new_new_18059_alt_18086, finch_size(__active_18058_alt_18067, 0), finch_size(__active_18058_alt_18067, 1), finch_size(G, 1))
            end
            __D_new_new_18059_in_dense_18089 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__D_new_new_18059_alt_18086, __D_new_new_18059_in_dense_18089, __active_18058_alt_18067, _D_new_new_18059, _D_prev_18057, _G_stored_18097, _G_stored_18110, _active_18058, D, G, ) = kernel_976d190c751a4ed98b36efb3cd16ebc3(__D_new_new_18059_use_dense_18104, __D_new_new_18059_alt_18086, __active_18058_alt_18067, _D_new_new_18059, _D_prev_18057, _G_stored_18097, _G_stored_18110, _active_18058, D, G, __D_new_new_18059_in_dense_18089)
            __D_new_new_18059_use_dense_18104 = glam_release!(__D_new_new_18059_use_dense_18104, glam_args)
        end
        if __D_new_new_18059_in_dense_18089[]
            (__D_new_new_18059_alt_18086, __D_new_new_18059_in_dense_18089, __active_18058_alt_18067, _D_new_new_18059, _D_prev_18057, _G_stored_18097, _G_stored_18110, _active_18058, D, G, ) = kernel_5633ef7f137949159278ec41d336637f(D, _D_new_new_18059, __D_new_new_18059_alt_18086, __D_new_new_18059_in_dense_18089, __active_18058_alt_18067, _D_prev_18057, _G_stored_18097, _G_stored_18110, _active_18058, G, finch_size(D, 0), finch_size(D, 1))
            __active_18058_size_18073 = glam_size(_active_18058, 0)
            __active_18058_size_18074 = glam_size(_active_18058, 1)
            _D_stored_18075 = glam_dimension_size(D, 0)
            _D_stored_18076 = glam_dimension_size(D, 1)
            __D_new_new_18059_stored_18077 = glam_nnz(_D_new_new_18059, __D_new_new_18059_nnz_count_18090, 0)
            __D_new_new_18059_stored_18078 = glam_nnz(_D_new_new_18059, __D_new_new_18059_nnz_count_18090, 1)
            __active_18058_est_18079 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            __active_18058_use_dense_18072 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__D_new_new_18059_alt_18086, __D_new_new_18059_in_dense_18089, __active_18058_alt_18067, __active_18058_use_dense_18072, _D_new_new_18059, _D_prev_18057, _G_stored_18097, _G_stored_18110, _active_18058, D, G, ) = kernel_43c6079ad9034223bd060956dd4981b8(_D_stored_18075, _D_stored_18076, __D_new_new_18059_stored_18077, __D_new_new_18059_stored_18078, __active_18058_size_18073, __active_18058_size_18074, __D_new_new_18059_alt_18086, __D_new_new_18059_in_dense_18089, __active_18058_alt_18067, _D_new_new_18059, _D_prev_18057, _G_stored_18097, _G_stored_18110, _active_18058, D, G, __active_18058_est_18079, __active_18058_use_dense_18072)
            __D_new_new_18059_stored_18077 = glam_release!(__D_new_new_18059_stored_18077, glam_args)
            __D_new_new_18059_stored_18078 = glam_release!(__D_new_new_18059_stored_18078, glam_args)
            __active_18058_est_18079 = glam_release!(__active_18058_est_18079, glam_args)
            __active_18058_size_18073 = glam_release!(__active_18058_size_18073, glam_args)
            __active_18058_size_18074 = glam_release!(__active_18058_size_18074, glam_args)
            _D_stored_18075 = glam_release!(_D_stored_18075, glam_args)
            _D_stored_18076 = glam_release!(_D_stored_18076, glam_args)
            if __active_18058_use_dense_18072[]
                __active_18058_nnz_count_18071 = glam_release!(__active_18058_nnz_count_18071, glam_args)
                _active_18058 = glam_release!(_active_18058, glam_args)
                _active_18058 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_new_new_18059, 0), finch_size(_D_new_new_18059, 1), ))
                __active_18058_nnz_count_18071 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__D_new_new_18059_alt_18086, __D_new_new_18059_in_dense_18089, __active_18058_alt_18067, _D_new_new_18059, _D_prev_18057, _G_stored_18097, _G_stored_18110, _active_18058, D, G, __active_18058_nnz_count_18071, ) = kernel_5f7b60d7d14a41878447292fc016a4e3(_D_new_new_18059, _D_prev_18057, D, __D_new_new_18059_alt_18086, __D_new_new_18059_in_dense_18089, __active_18058_alt_18067, _G_stored_18097, _G_stored_18110, G, _active_18058, __active_18058_nnz_count_18071, finch_size(_D_new_new_18059, 0), finch_size(_D_new_new_18059, 1))
                __active_18058_use_dense_18072 = glam_release!(__active_18058_use_dense_18072, glam_args)
                __active_18058_stored_18080 = glam_nnz(_active_18058, __active_18058_nnz_count_18071, 0)
                __active_18058_stored_18081 = glam_nnz(_active_18058, __active_18058_nnz_count_18071, 1)
                __active_18058_size_18082 = glam_size(_active_18058, 0)
                __active_18058_size_18083 = glam_size(_active_18058, 1)
                __active_18058_use_dense_18072 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __active_18058_to_sparse_18084 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_new_new_18059_alt_18086, __D_new_new_18059_in_dense_18089, __active_18058_alt_18067, __active_18058_to_sparse_18084, __active_18058_use_dense_18072, _D_new_new_18059, _D_prev_18057, _G_stored_18097, _G_stored_18110, _active_18058, D, G, ) = kernel_102a896724064efd9f6f8db8e232643e(__active_18058_stored_18080, __active_18058_stored_18081, __active_18058_size_18082, __active_18058_size_18083, __D_new_new_18059_alt_18086, __D_new_new_18059_in_dense_18089, __active_18058_alt_18067, _D_new_new_18059, _D_prev_18057, _G_stored_18097, _G_stored_18110, _active_18058, D, G, __active_18058_use_dense_18072, __active_18058_to_sparse_18084)
                __active_18058_size_18082 = glam_release!(__active_18058_size_18082, glam_args)
                __active_18058_size_18083 = glam_release!(__active_18058_size_18083, glam_args)
                __active_18058_stored_18080 = glam_release!(__active_18058_stored_18080, glam_args)
                __active_18058_stored_18081 = glam_release!(__active_18058_stored_18081, glam_args)
                if __active_18058_to_sparse_18084[]
                    __active_18058_to_sparse_18084 = glam_release!(__active_18058_to_sparse_18084, glam_args)
                    __active_18058_alt_18067 = glam_release!(__active_18058_alt_18067, glam_args)
                    __active_18058_alt_18067 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_active_18058, 0), finch_size(_active_18058, 1), ))
                    (__D_new_new_18059_alt_18086, __D_new_new_18059_in_dense_18089, __active_18058_alt_18067, __active_18058_use_dense_18072, _D_new_new_18059, _D_prev_18057, _G_stored_18097, _G_stored_18110, _active_18058, D, G, ) = kernel_565a99494d6d4381b57afd37829569e9(_active_18058, __D_new_new_18059_alt_18086, __D_new_new_18059_in_dense_18089, __active_18058_use_dense_18072, _D_new_new_18059, _D_prev_18057, _G_stored_18097, _G_stored_18110, D, G, __active_18058_alt_18067, finch_size(_active_18058, 0), finch_size(_active_18058, 1))
                else
                    __active_18058_to_sparse_18084 = glam_release!(__active_18058_to_sparse_18084, glam_args)
                end
            else
                __active_18058_alt_18067 = glam_release!(__active_18058_alt_18067, glam_args)
                __active_18058_alt_18067 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_D_new_new_18059, 0), finch_size(_D_new_new_18059, 1), ))
                (__D_new_new_18059_alt_18086, __D_new_new_18059_in_dense_18089, __active_18058_alt_18067, __active_18058_use_dense_18072, _D_new_new_18059, _D_prev_18057, _G_stored_18097, _G_stored_18110, _active_18058, D, G, ) = kernel_40a27836417547bd96083810aca1aa85(_D_new_new_18059, _D_prev_18057, D, __D_new_new_18059_alt_18086, __D_new_new_18059_in_dense_18089, __active_18058_use_dense_18072, _G_stored_18097, _G_stored_18110, _active_18058, G, __active_18058_alt_18067, finch_size(_D_new_new_18059, 0), finch_size(_D_new_new_18059, 1))
            end
        else
            (__D_new_new_18059_alt_18086, __D_new_new_18059_in_dense_18089, __active_18058_alt_18067, _D_new_new_18059, _D_prev_18057, _G_stored_18097, _G_stored_18110, _active_18058, D, G, ) = kernel_94334d8ebcf64863aecad52f96133789(D, __D_new_new_18059_alt_18086, __D_new_new_18059_in_dense_18089, __active_18058_alt_18067, _D_new_new_18059, _D_prev_18057, _G_stored_18097, _G_stored_18110, _active_18058, G, finch_size(D, 0), finch_size(D, 1))
            __active_18058_size_18073 = glam_size(_active_18058, 0)
            __active_18058_size_18074 = glam_size(_active_18058, 1)
            _D_stored_18075 = glam_dimension_size(D, 0)
            _D_stored_18076 = glam_dimension_size(D, 1)
            __D_new_new_18059_stored_18077 = glam_dimension_size(__D_new_new_18059_alt_18086, 0)
            __D_new_new_18059_stored_18078 = glam_dimension_size(__D_new_new_18059_alt_18086, 1)
            __active_18058_est_18079 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            __active_18058_use_dense_18072 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__D_new_new_18059_alt_18086, __D_new_new_18059_in_dense_18089, __active_18058_alt_18067, __active_18058_use_dense_18072, _D_new_new_18059, _D_prev_18057, _G_stored_18097, _G_stored_18110, _active_18058, D, G, ) = kernel_43c6079ad9034223bd060956dd4981b8(_D_stored_18075, _D_stored_18076, __D_new_new_18059_stored_18077, __D_new_new_18059_stored_18078, __active_18058_size_18073, __active_18058_size_18074, __D_new_new_18059_alt_18086, __D_new_new_18059_in_dense_18089, __active_18058_alt_18067, _D_new_new_18059, _D_prev_18057, _G_stored_18097, _G_stored_18110, _active_18058, D, G, __active_18058_est_18079, __active_18058_use_dense_18072)
            __D_new_new_18059_stored_18077 = glam_release!(__D_new_new_18059_stored_18077, glam_args)
            __D_new_new_18059_stored_18078 = glam_release!(__D_new_new_18059_stored_18078, glam_args)
            __active_18058_est_18079 = glam_release!(__active_18058_est_18079, glam_args)
            __active_18058_size_18073 = glam_release!(__active_18058_size_18073, glam_args)
            __active_18058_size_18074 = glam_release!(__active_18058_size_18074, glam_args)
            _D_stored_18075 = glam_release!(_D_stored_18075, glam_args)
            _D_stored_18076 = glam_release!(_D_stored_18076, glam_args)
            if __active_18058_use_dense_18072[]
                __active_18058_nnz_count_18071 = glam_release!(__active_18058_nnz_count_18071, glam_args)
                _active_18058 = glam_release!(_active_18058, glam_args)
                _active_18058 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__D_new_new_18059_alt_18086, 0), finch_size(__D_new_new_18059_alt_18086, 1), ))
                __active_18058_nnz_count_18071 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__D_new_new_18059_alt_18086, __D_new_new_18059_in_dense_18089, __active_18058_alt_18067, _D_new_new_18059, _D_prev_18057, _G_stored_18097, _G_stored_18110, _active_18058, D, G, __active_18058_nnz_count_18071, ) = kernel_322a612b35cb41bb930302f589036157(__D_new_new_18059_alt_18086, _D_prev_18057, D, __D_new_new_18059_in_dense_18089, __active_18058_alt_18067, _D_new_new_18059, _G_stored_18097, _G_stored_18110, G, _active_18058, __active_18058_nnz_count_18071, finch_size(__D_new_new_18059_alt_18086, 0), finch_size(__D_new_new_18059_alt_18086, 1))
                __active_18058_use_dense_18072 = glam_release!(__active_18058_use_dense_18072, glam_args)
                __active_18058_stored_18080 = glam_nnz(_active_18058, __active_18058_nnz_count_18071, 0)
                __active_18058_stored_18081 = glam_nnz(_active_18058, __active_18058_nnz_count_18071, 1)
                __active_18058_size_18082 = glam_size(_active_18058, 0)
                __active_18058_size_18083 = glam_size(_active_18058, 1)
                __active_18058_use_dense_18072 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __active_18058_to_sparse_18084 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_new_new_18059_alt_18086, __D_new_new_18059_in_dense_18089, __active_18058_alt_18067, __active_18058_to_sparse_18084, __active_18058_use_dense_18072, _D_new_new_18059, _D_prev_18057, _G_stored_18097, _G_stored_18110, _active_18058, D, G, ) = kernel_102a896724064efd9f6f8db8e232643e(__active_18058_stored_18080, __active_18058_stored_18081, __active_18058_size_18082, __active_18058_size_18083, __D_new_new_18059_alt_18086, __D_new_new_18059_in_dense_18089, __active_18058_alt_18067, _D_new_new_18059, _D_prev_18057, _G_stored_18097, _G_stored_18110, _active_18058, D, G, __active_18058_use_dense_18072, __active_18058_to_sparse_18084)
                __active_18058_size_18082 = glam_release!(__active_18058_size_18082, glam_args)
                __active_18058_size_18083 = glam_release!(__active_18058_size_18083, glam_args)
                __active_18058_stored_18080 = glam_release!(__active_18058_stored_18080, glam_args)
                __active_18058_stored_18081 = glam_release!(__active_18058_stored_18081, glam_args)
                if __active_18058_to_sparse_18084[]
                    __active_18058_to_sparse_18084 = glam_release!(__active_18058_to_sparse_18084, glam_args)
                    __active_18058_alt_18067 = glam_release!(__active_18058_alt_18067, glam_args)
                    __active_18058_alt_18067 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_active_18058, 0), finch_size(_active_18058, 1), ))
                    (__D_new_new_18059_alt_18086, __D_new_new_18059_in_dense_18089, __active_18058_alt_18067, __active_18058_use_dense_18072, _D_new_new_18059, _D_prev_18057, _G_stored_18097, _G_stored_18110, _active_18058, D, G, ) = kernel_565a99494d6d4381b57afd37829569e9(_active_18058, __D_new_new_18059_alt_18086, __D_new_new_18059_in_dense_18089, __active_18058_use_dense_18072, _D_new_new_18059, _D_prev_18057, _G_stored_18097, _G_stored_18110, D, G, __active_18058_alt_18067, finch_size(_active_18058, 0), finch_size(_active_18058, 1))
                else
                    __active_18058_to_sparse_18084 = glam_release!(__active_18058_to_sparse_18084, glam_args)
                end
            else
                __active_18058_alt_18067 = glam_release!(__active_18058_alt_18067, glam_args)
                __active_18058_alt_18067 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(__D_new_new_18059_alt_18086, 0), finch_size(__D_new_new_18059_alt_18086, 1), ))
                (__D_new_new_18059_alt_18086, __D_new_new_18059_in_dense_18089, __active_18058_alt_18067, __active_18058_use_dense_18072, _D_new_new_18059, _D_prev_18057, _G_stored_18097, _G_stored_18110, _active_18058, D, G, ) = kernel_820d06f7ff7e4ab0ba9ba446e47f5ed5(__D_new_new_18059_alt_18086, _D_prev_18057, D, __D_new_new_18059_in_dense_18089, __active_18058_use_dense_18072, _D_new_new_18059, _G_stored_18097, _G_stored_18110, _active_18058, G, __active_18058_alt_18067, finch_size(__D_new_new_18059_alt_18086, 0), finch_size(__D_new_new_18059_alt_18086, 1))
            end
        end
        __active_18058_in_dense_18070 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (__D_new_new_18059_alt_18086, __D_new_new_18059_in_dense_18089, __active_18058_alt_18067, __active_18058_in_dense_18070, __active_18058_use_dense_18072, _D_new_new_18059, _D_prev_18057, _G_stored_18097, _G_stored_18110, _active_18058, D, G, ) = kernel_59d828fe0c5f405fa758eb6f8c4e4c36(__active_18058_use_dense_18072, __D_new_new_18059_alt_18086, __D_new_new_18059_in_dense_18089, __active_18058_alt_18067, _D_new_new_18059, _D_prev_18057, _G_stored_18097, _G_stored_18110, _active_18058, D, G, __active_18058_in_dense_18070)
        if __active_18058_use_dense_18072[]
            __active_18058_use_dense_18072 = glam_release!(__active_18058_use_dense_18072, glam_args)
            _changed_18060 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__D_new_new_18059_alt_18086, __D_new_new_18059_in_dense_18089, __active_18058_alt_18067, __active_18058_in_dense_18070, _D_new_new_18059, _D_prev_18057, _G_stored_18097, _G_stored_18110, _active_18058, _changed_18060, D, G, ) = kernel_eca74768c28641e1844ba5f11a1edbd7(_active_18058, D, _D_prev_18057, __D_new_new_18059_alt_18086, __D_new_new_18059_in_dense_18089, __active_18058_alt_18067, __active_18058_in_dense_18070, _D_new_new_18059, _G_stored_18097, _G_stored_18110, G, _changed_18060, finch_size(_active_18058, 0), finch_size(_active_18058, 1))
        else
            __active_18058_use_dense_18072 = glam_release!(__active_18058_use_dense_18072, glam_args)
            _changed_18060 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__D_new_new_18059_alt_18086, __D_new_new_18059_in_dense_18089, __active_18058_alt_18067, __active_18058_in_dense_18070, _D_new_new_18059, _D_prev_18057, _G_stored_18097, _G_stored_18110, _active_18058, _changed_18060, D, G, ) = kernel_d3495c1a1885443aa71e5394191db556(__active_18058_alt_18067, D, _D_prev_18057, __D_new_new_18059_alt_18086, __D_new_new_18059_in_dense_18089, __active_18058_in_dense_18070, _D_new_new_18059, _G_stored_18097, _G_stored_18110, _active_18058, G, _changed_18060, finch_size(__active_18058_alt_18067, 0), finch_size(__active_18058_alt_18067, 1))
        end
    end
    _changed_18060 = glam_release!(_changed_18060, glam_args)
    __active_18058_in_alt_18085 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__D_new_new_18059_in_dense_18089, __active_18058_in_alt_18085, D, ) = kernel_7e46239a40264e1ca839019e875dd0ea(__active_18058_in_dense_18070, __D_new_new_18059_in_dense_18089, D, __active_18058_in_alt_18085)
    __D_new_new_18059_alt_18086 = glam_release!(__D_new_new_18059_alt_18086, glam_args)
    __D_new_new_18059_nnz_count_18090 = glam_release!(__D_new_new_18059_nnz_count_18090, glam_args)
    __active_18058_alt_18067 = glam_release!(__active_18058_alt_18067, glam_args)
    __active_18058_in_dense_18070 = glam_release!(__active_18058_in_dense_18070, glam_args)
    __active_18058_nnz_count_18071 = glam_release!(__active_18058_nnz_count_18071, glam_args)
    _D_new_new_18059 = glam_release!(_D_new_new_18059, glam_args)
    _D_prev_18057 = glam_release!(_D_prev_18057, glam_args)
    _G_stored_18097 = glam_release!(_G_stored_18097, glam_args)
    _G_stored_18110 = glam_release!(_G_stored_18110, glam_args)
    _active_18058 = glam_release!(_active_18058, glam_args)
    if __active_18058_in_alt_18085[]
        __active_18058_in_alt_18085 = glam_release!(__active_18058_in_alt_18085, glam_args)
    else
        __active_18058_in_alt_18085 = glam_release!(__active_18058_in_alt_18085, glam_args)
    end
    __D_new_new_18059_in_alt_18117 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__D_new_new_18059_in_alt_18117, D, ) = kernel_ef7ffea66da240839f416ab293975134(__D_new_new_18059_in_dense_18089, D, __D_new_new_18059_in_alt_18117)
    __D_new_new_18059_in_dense_18089 = glam_release!(__D_new_new_18059_in_dense_18089, glam_args)
    if __D_new_new_18059_in_alt_18117[]
        __D_new_new_18059_in_alt_18117 = glam_release!(__D_new_new_18059_in_alt_18117, glam_args)
    else
        __D_new_new_18059_in_alt_18117 = glam_release!(__D_new_new_18059_in_alt_18117, glam_args)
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
