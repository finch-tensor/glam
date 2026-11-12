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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#17922 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17921 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17922_nnz_count#17935 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_prev#17921, #active#17922, D, D_new, G, ##active#17922_nnz_count#17935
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
    Finch.@finch_kernel function kernel_e2d097a7b2434bb99f55ec0299fa55dd_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8)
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

function kernel_e2d097a7b2434bb99f55ec0299fa55dd(v0, v1, v2, v3, v4, v5, v6, v7, v8)
    glam_s_v6 = Finch.Scalar{0, Int64}(glam_scalar_value(v6))
    glam_results = kernel_e2d097a7b2434bb99f55ec0299fa55dd_scalars(v0, v1, v2, v3, v4, v5, glam_s_v6, v7, v8)
    glam_scalar_store!(v6, glam_s_v6)
    return map(x -> x === glam_s_v6 ? v6 : x, glam_results)
end

# block kernel 1
# arguments: #D_new_new#17923 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17921 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#17922 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#17924 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_new_new#17923, #D_prev#17921, #active#17922, #changed#17924, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_88faba59c98a4d77b10f77ba05c20dc7_scalars(v0,v1,v2,v3,v4,v5)
        v5[] := true
        return v0,v1,v2,v5,v3,v4
    end
end)

function kernel_88faba59c98a4d77b10f77ba05c20dc7(v0, v1, v2, v3, v4, v5)
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_results = kernel_88faba59c98a4d77b10f77ba05c20dc7_scalars(v0, v1, v2, v3, v4, glam_s_v5)
    glam_scalar_store!(v5, glam_s_v5)
    return map(x -> x === glam_s_v5 ? v5 : x, glam_results)
end

# block kernel 2
# arguments: ##active#17922_alt#17931 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#17923 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17921 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#17922 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #changed#17924 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#17922_in_dense#17934 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#17922_alt#17931, ##active#17922_in_dense#17934, #D_new_new#17923, #D_prev#17921, #active#17922, #changed#17924, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_ef98ac3abd764bfda816a05da981f516_scalars(v0,v1,v2,v3,v4,v5,v6,v7)
        v7[] := true
        return v0,v7,v1,v2,v3,v4,v5,v6
    end
end)

function kernel_ef98ac3abd764bfda816a05da981f516(v0, v1, v2, v3, v4, v5, v6, v7)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_results = kernel_ef98ac3abd764bfda816a05da981f516_scalars(v0, v1, v2, v3, glam_s_v4, v5, v6, glam_s_v7)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 3
# arguments: ##D_new_new#17923_alt#17950 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#17922_alt#17931 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#17922_in_dense#17934 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#17923 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17921 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#17922 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #changed#17924 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17923_in_dense#17953 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#17923_alt#17950, ##D_new_new#17923_in_dense#17953, ##active#17922_alt#17931, ##active#17922_in_dense#17934, #D_new_new#17923, #D_prev#17921, #active#17922, #changed#17924, D, G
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
    Finch.@finch_kernel function kernel_c3f879f3c9f84a3ab2bc7be526be876a_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v9[] := true
        return v0,v9,v1,v2,v3,v4,v5,v6,v7,v8
    end
end)

function kernel_c3f879f3c9f84a3ab2bc7be526be876a(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_results = kernel_c3f879f3c9f84a3ab2bc7be526be876a_scalars(v0, v1, glam_s_v2, v3, v4, v5, glam_s_v6, v7, v8, glam_s_v9)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v6 ? v6 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 4
# arguments: ##active#17922_stored#17958 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#17922_stored#17959 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#17960 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#17961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#17923_size#17956 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#17923_size#17957 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#17923_alt#17950 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#17922_alt#17931 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#17923 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17921 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#17974 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#17922 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17923_est#17962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#17923_use_dense#17955 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#17923_alt#17950, ##D_new_new#17923_use_dense#17955, ##active#17922_alt#17931, #D_new_new#17923, #D_prev#17921, #G_stored#17961, #G_stored#17974, #active#17922, D, G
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
    Finch.@finch_kernel function kernel_7f0cdb2d75744f9196122f313c1b1b58_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14[] := min(((max(v0[],1) * max(min(v1[],v2[]),1)) * max(v3[],1)),(v4[] * v5[]))
        v15[] := (v14[] > (0.04 * (v4[] * v5[])))
        return v6,v15,v7,v8,v9,v3,v10,v11,v12,v13
    end
end)

function kernel_7f0cdb2d75744f9196122f313c1b1b58(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0, Int64}(glam_scalar_value(v5))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_results = kernel_7f0cdb2d75744f9196122f313c1b1b58_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, v8, v9, glam_s_v10, v11, v12, v13, glam_s_v14, glam_s_v15)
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
# arguments: #active#17922 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17923_alt#17950 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#17922_alt#17931 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17921 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#17961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17974 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#17923 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17923_nnz_count#17954 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_new_new#17923_alt#17950, ##active#17922_alt#17931, #D_new_new#17923, #D_prev#17921, #G_stored#17961, #G_stored#17974, #active#17922, D, G, ##D_new_new#17923_nnz_count#17954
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
    Finch.@finch_kernel function kernel_efb2565e51b841629ba682cf17941a86_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13)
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

function kernel_efb2565e51b841629ba682cf17941a86(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v13)
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_results = kernel_efb2565e51b841629ba682cf17941a86_scalars(v0, v1, v2, v3, v4, glam_s_v5, glam_s_v6, v7, v8, glam_s_v9, v10, v11, v13)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x, glam_results)
end

# block kernel 6
# arguments: ##D_new_new#17923_stored#17963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#17923_stored#17964 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#17923_size#17965 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#17923_size#17966 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#17923_alt#17950 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#17922_alt#17931 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#17923 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17921 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#17961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17974 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#17922 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17923_use_dense#17955 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#17923_to_sparse#17967 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#17923_alt#17950, ##D_new_new#17923_to_sparse#17967, ##D_new_new#17923_use_dense#17955, ##active#17922_alt#17931, #D_new_new#17923, #D_prev#17921, #G_stored#17961, #G_stored#17974, #active#17922, D, G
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
    Finch.@finch_kernel function kernel_9cfb3c0b147e41ce9ed9dac683b282d2_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v13[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= !(v13[])
        return v4,v14,v13,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

function kernel_9cfb3c0b147e41ce9ed9dac683b282d2(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v13 = Finch.Scalar{false, Bool}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{false, Bool}(glam_scalar_value(v14))
    glam_results = kernel_9cfb3c0b147e41ce9ed9dac683b282d2_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, v5, v6, v7, glam_s_v8, glam_s_v9, v10, v11, v12, glam_s_v13, glam_s_v14)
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
# arguments: #D_new_new#17923 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17923_use_dense#17955 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#17922_alt#17931 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17921 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#17961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17974 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#17922 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17923_alt#17950 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#17923_alt#17950, ##D_new_new#17923_use_dense#17955, ##active#17922_alt#17931, #D_new_new#17923, #D_prev#17921, #G_stored#17961, #G_stored#17974, #active#17922, D, G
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
    Finch.@finch_kernel function kernel_d897893fbd444312bc5260a1ba331146_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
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

function kernel_d897893fbd444312bc5260a1ba331146(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_results = kernel_d897893fbd444312bc5260a1ba331146_scalars(v0, glam_s_v1, v2, v3, glam_s_v4, glam_s_v5, v6, v7, v8, v9, v10, v11)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    return map(x -> x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 8
# arguments: #active#17922 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17923_use_dense#17955 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#17922_alt#17931 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#17923 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17921 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#17961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17974 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17923_alt#17950 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#17923_alt#17950, ##D_new_new#17923_use_dense#17955, ##active#17922_alt#17931, #D_new_new#17923, #D_prev#17921, #G_stored#17961, #G_stored#17974, #active#17922, D, G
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
    Finch.@finch_kernel function kernel_3f53b99839294676bb09700ce429a8f8_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13)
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

function kernel_3f53b99839294676bb09700ce429a8f8(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v13)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_results = kernel_3f53b99839294676bb09700ce429a8f8_scalars(v0, v1, glam_s_v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, v11, v13)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 9
# arguments: ##D_new_new#17923_use_dense#17955 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#17923_alt#17950 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#17922_alt#17931 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#17923 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17921 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#17961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17974 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#17922 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17923_in_dense#17953 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#17923_alt#17950, ##D_new_new#17923_in_dense#17953, ##active#17922_alt#17931, #D_new_new#17923, #D_prev#17921, #G_stored#17961, #G_stored#17974, #active#17922, D, G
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
    Finch.@finch_kernel function kernel_7aea8ab9aa53421d9ebaa1d2323fd226_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10 .= false
        v10[] <<Finch.initwrite(false)>>= v0[]
        return v1,v10,v2,v3,v4,v5,v6,v7,v8,v9
    end
end)

function kernel_7aea8ab9aa53421d9ebaa1d2323fd226(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_results = kernel_7aea8ab9aa53421d9ebaa1d2323fd226_scalars(glam_s_v0, v1, v2, v3, v4, glam_s_v5, glam_s_v6, v7, v8, v9, glam_s_v10)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 10
# arguments: ###active#17922_alt#17931_size#17971 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#17922_alt#17931_stored#17972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#17973 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#17974 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#17923_size#17969 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#17923_size#17970 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#17923_alt#17950 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#17922_alt#17931 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#17923 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17921 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#17961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#17922 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17923_est#17975 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#17923_use_dense#17968 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#17923_alt#17950, ##D_new_new#17923_use_dense#17968, ##active#17922_alt#17931, #D_new_new#17923, #D_prev#17921, #G_stored#17961, #G_stored#17974, #active#17922, D, G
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
    Finch.@finch_kernel function kernel_ac3426f226be410bb0fa212c9979d049_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14[] := min(((max(v0[],1) * max(min(v1[],v2[]),1)) * max(v3[],1)),(v4[] * v5[]))
        v15[] := (v14[] > (0.04 * (v4[] * v5[])))
        return v6,v15,v7,v8,v9,v10,v3,v11,v12,v13
    end
end)

function kernel_ac3426f226be410bb0fa212c9979d049(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v0 = Finch.Scalar{0, Int64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0, Int64}(glam_scalar_value(v5))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_results = kernel_ac3426f226be410bb0fa212c9979d049_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, v8, v9, glam_s_v10, v11, v12, v13, glam_s_v14, glam_s_v15)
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
# arguments: ##active#17922_alt#17931 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17923_alt#17950 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17921 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#17961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17974 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#17922 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#17923 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17923_nnz_count#17954 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_new_new#17923_alt#17950, ##active#17922_alt#17931, #D_new_new#17923, #D_prev#17921, #G_stored#17961, #G_stored#17974, #active#17922, D, G, ##D_new_new#17923_nnz_count#17954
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
    Finch.@finch_kernel function kernel_5241f986eddc42bcac0d4a16261a912f_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13)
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

function kernel_5241f986eddc42bcac0d4a16261a912f(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v13)
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_results = kernel_5241f986eddc42bcac0d4a16261a912f_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, v7, v8, glam_s_v9, v10, v11, v13)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 12
# arguments: ##D_new_new#17923_stored#17976 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#17923_stored#17977 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#17923_size#17978 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#17923_size#17979 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#17923_alt#17950 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#17922_alt#17931 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#17923 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17921 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#17961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17974 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#17922 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17923_use_dense#17968 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#17923_to_sparse#17980 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#17923_alt#17950, ##D_new_new#17923_to_sparse#17980, ##D_new_new#17923_use_dense#17968, ##active#17922_alt#17931, #D_new_new#17923, #D_prev#17921, #G_stored#17961, #G_stored#17974, #active#17922, D, G
# reuses kernel_9cfb3c0b147e41ce9ed9dac683b282d2

# block kernel 13
# arguments: #D_new_new#17923 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17923_use_dense#17968 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#17922_alt#17931 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17921 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#17961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17974 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#17922 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17923_alt#17950 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#17923_alt#17950, ##D_new_new#17923_use_dense#17968, ##active#17922_alt#17931, #D_new_new#17923, #D_prev#17921, #G_stored#17961, #G_stored#17974, #active#17922, D, G
# reuses kernel_d897893fbd444312bc5260a1ba331146

# block kernel 14
# arguments: ##active#17922_alt#17931 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17923_use_dense#17968 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#17923 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17921 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#17961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17974 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#17922 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17923_alt#17950 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#17923_alt#17950, ##D_new_new#17923_use_dense#17968, ##active#17922_alt#17931, #D_new_new#17923, #D_prev#17921, #G_stored#17961, #G_stored#17974, #active#17922, D, G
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
    Finch.@finch_kernel function kernel_88dc914597994b0bb03413237b01151b_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13)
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

function kernel_88dc914597994b0bb03413237b01151b(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v13)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_results = kernel_88dc914597994b0bb03413237b01151b_scalars(v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, v7, v8, v9, v10, v11, v13)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    return map(x -> x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 15
# arguments: ##D_new_new#17923_use_dense#17968 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#17923_alt#17950 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#17922_alt#17931 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#17923 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17921 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#17961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17974 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#17922 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17923_in_dense#17953 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#17923_alt#17950, ##D_new_new#17923_in_dense#17953, ##active#17922_alt#17931, #D_new_new#17923, #D_prev#17921, #G_stored#17961, #G_stored#17974, #active#17922, D, G
# reuses kernel_7aea8ab9aa53421d9ebaa1d2323fd226

# block kernel 16
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#17923 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17923_alt#17950 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17923_in_dense#17953 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#17922_alt#17931 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17921 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#17961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17974 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#17922 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#17923_alt#17950, ##D_new_new#17923_in_dense#17953, ##active#17922_alt#17931, #D_new_new#17923, #D_prev#17921, #G_stored#17961, #G_stored#17974, #active#17922, D, G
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
    Finch.@finch_kernel function kernel_425e92b85ef8479d9902445898d3b394_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        for v24 = 1:v10
            for v25 = 1:v11
                v0[v25,v24] <<min>>= v1[v25,v24]
            end
        end
        return v2,v3,v4,v1,v5,v6,v7,v8,v0,v9
    end
end)

function kernel_425e92b85ef8479d9902445898d3b394(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_results = kernel_425e92b85ef8479d9902445898d3b394_scalars(v0, v1, v2, glam_s_v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, v11)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 17
# arguments: #D_stored#17939 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_stored#17940 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#17923_stored#17941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#17923_stored#17942 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#17922_size#17937 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#17922_size#17938 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#17923_alt#17950 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17923_in_dense#17953 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#17922_alt#17931 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#17923 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17921 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#17961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17974 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#17922 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#17922_est#17943 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#17922_use_dense#17936 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#17923_alt#17950, ##D_new_new#17923_in_dense#17953, ##active#17922_alt#17931, ##active#17922_use_dense#17936, #D_new_new#17923, #D_prev#17921, #G_stored#17961, #G_stored#17974, #active#17922, D, G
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
    Finch.@finch_kernel function kernel_dcb58bdb15f84fa69f6d4b6a1b863562_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16[] := min(min((v0[] * v1[]),(v2[] * v3[])),(v4[] * v5[]))
        v17[] := (v16[] > (0.04 * (v4[] * v5[])))
        return v6,v7,v8,v17,v9,v10,v11,v12,v13,v14,v15
    end
end)

function kernel_dcb58bdb15f84fa69f6d4b6a1b863562(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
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
    glam_results = kernel_dcb58bdb15f84fa69f6d4b6a1b863562_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, v8, v9, v10, glam_s_v11, glam_s_v12, v13, v14, v15, glam_s_v16, glam_s_v17)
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
# arguments: #D_new_new#17923 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17921 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17923_alt#17950 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17923_in_dense#17953 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#17922_alt#17931 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#17961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17974 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#17922 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17922_nnz_count#17935 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_new_new#17923_alt#17950, ##D_new_new#17923_in_dense#17953, ##active#17922_alt#17931, #D_new_new#17923, #D_prev#17921, #G_stored#17961, #G_stored#17974, #active#17922, D, G, ##active#17922_nnz_count#17935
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
    Finch.@finch_kernel function kernel_de8517d45fc4462686eb5de4c7a37e8e_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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

function kernel_de8517d45fc4462686eb5de4c7a37e8e(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_results = kernel_de8517d45fc4462686eb5de4c7a37e8e_scalars(v0, v1, v2, v3, glam_s_v4, v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10, v11, v12)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 19
# arguments: ##active#17922_stored#17944 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#17922_stored#17945 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#17922_size#17946 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#17922_size#17947 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#17923_alt#17950 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17923_in_dense#17953 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#17922_alt#17931 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#17923 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17921 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#17961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17974 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#17922 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#17922_use_dense#17936 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#17922_to_sparse#17948 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#17923_alt#17950, ##D_new_new#17923_in_dense#17953, ##active#17922_alt#17931, ##active#17922_to_sparse#17948, ##active#17922_use_dense#17936, #D_new_new#17923, #D_prev#17921, #G_stored#17961, #G_stored#17974, #active#17922, D, G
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
    Finch.@finch_kernel function kernel_a42d443f2fb14da2b82aa4bf377e36e8_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= !(v14[])
        return v4,v5,v6,v15,v14,v7,v8,v9,v10,v11,v12,v13
    end
end)

function kernel_a42d443f2fb14da2b82aa4bf377e36e8(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v14 = Finch.Scalar{false, Bool}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_results = kernel_a42d443f2fb14da2b82aa4bf377e36e8_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, glam_s_v5, v6, v7, v8, glam_s_v9, glam_s_v10, v11, v12, v13, glam_s_v14, glam_s_v15)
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
# arguments: #active#17922 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17923_alt#17950 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17923_in_dense#17953 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#17922_use_dense#17936 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#17923 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17921 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#17961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17974 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#17922_alt#17931 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#17923_alt#17950, ##D_new_new#17923_in_dense#17953, ##active#17922_alt#17931, ##active#17922_use_dense#17936, #D_new_new#17923, #D_prev#17921, #G_stored#17961, #G_stored#17974, #active#17922, D, G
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
    Finch.@finch_kernel function kernel_692acdb9f1fc43e7b4de60f650b9a2a7_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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

function kernel_692acdb9f1fc43e7b4de60f650b9a2a7(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_results = kernel_692acdb9f1fc43e7b4de60f650b9a2a7_scalars(v0, v1, glam_s_v2, glam_s_v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, v11, v12)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 21
# arguments: #D_new_new#17923 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17921 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17923_alt#17950 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17923_in_dense#17953 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#17922_use_dense#17936 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#17961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17974 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#17922 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#17922_alt#17931 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#17923_alt#17950, ##D_new_new#17923_in_dense#17953, ##active#17922_alt#17931, ##active#17922_use_dense#17936, #D_new_new#17923, #D_prev#17921, #G_stored#17961, #G_stored#17974, #active#17922, D, G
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
    Finch.@finch_kernel function kernel_a802237e6897428c9b94325dc08c0184_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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

function kernel_a802237e6897428c9b94325dc08c0184(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_results = kernel_a802237e6897428c9b94325dc08c0184_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, v10, v11, v12)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 22
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17923_alt#17950 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17923_in_dense#17953 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#17922_alt#17931 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#17923 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17921 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#17961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17974 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#17922 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#17923_alt#17950, ##D_new_new#17923_in_dense#17953, ##active#17922_alt#17931, #D_new_new#17923, #D_prev#17921, #G_stored#17961, #G_stored#17974, #active#17922, D, G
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
    Finch.@finch_kernel function kernel_0bbde16193034c2bbacc61570435e957_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        for v24 = 1:v10
            for v25 = 1:v11
                v0[v25,v24] <<min>>= v1[v25,v24]
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v0,v9
    end
end)

function kernel_0bbde16193034c2bbacc61570435e957(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_results = kernel_0bbde16193034c2bbacc61570435e957_scalars(v0, v1, glam_s_v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, v11)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 23
# arguments: #D_stored#17939 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_stored#17940 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#17923_stored#17941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#17923_stored#17942 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#17922_size#17937 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#17922_size#17938 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#17923_alt#17950 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17923_in_dense#17953 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#17922_alt#17931 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#17923 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17921 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#17961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17974 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#17922 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#17922_est#17943 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#17922_use_dense#17936 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#17923_alt#17950, ##D_new_new#17923_in_dense#17953, ##active#17922_alt#17931, ##active#17922_use_dense#17936, #D_new_new#17923, #D_prev#17921, #G_stored#17961, #G_stored#17974, #active#17922, D, G
# reuses kernel_dcb58bdb15f84fa69f6d4b6a1b863562

# block kernel 24
# arguments: ##D_new_new#17923_alt#17950 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17921 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17923_in_dense#17953 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#17922_alt#17931 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#17923 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#17961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17974 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#17922 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17922_nnz_count#17935 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_new_new#17923_alt#17950, ##D_new_new#17923_in_dense#17953, ##active#17922_alt#17931, #D_new_new#17923, #D_prev#17921, #G_stored#17961, #G_stored#17974, #active#17922, D, G, ##active#17922_nnz_count#17935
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
    Finch.@finch_kernel function kernel_7253bdddb54048ceb1f836d7d176c15b_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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

function kernel_7253bdddb54048ceb1f836d7d176c15b(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_results = kernel_7253bdddb54048ceb1f836d7d176c15b_scalars(v0, v1, v2, glam_s_v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10, v11, v12)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 25
# arguments: ##active#17922_stored#17944 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#17922_stored#17945 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#17922_size#17946 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#17922_size#17947 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#17923_alt#17950 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17923_in_dense#17953 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#17922_alt#17931 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#17923 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17921 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#17961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17974 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#17922 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#17922_use_dense#17936 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#17922_to_sparse#17948 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#17923_alt#17950, ##D_new_new#17923_in_dense#17953, ##active#17922_alt#17931, ##active#17922_to_sparse#17948, ##active#17922_use_dense#17936, #D_new_new#17923, #D_prev#17921, #G_stored#17961, #G_stored#17974, #active#17922, D, G
# reuses kernel_a42d443f2fb14da2b82aa4bf377e36e8

# block kernel 26
# arguments: #active#17922 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17923_alt#17950 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17923_in_dense#17953 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#17922_use_dense#17936 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#17923 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17921 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#17961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17974 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#17922_alt#17931 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#17923_alt#17950, ##D_new_new#17923_in_dense#17953, ##active#17922_alt#17931, ##active#17922_use_dense#17936, #D_new_new#17923, #D_prev#17921, #G_stored#17961, #G_stored#17974, #active#17922, D, G
# reuses kernel_692acdb9f1fc43e7b4de60f650b9a2a7

# block kernel 27
# arguments: ##D_new_new#17923_alt#17950 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17921 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17923_in_dense#17953 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#17922_use_dense#17936 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#17923 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#17961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17974 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#17922 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#17922_alt#17931 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#17923_alt#17950, ##D_new_new#17923_in_dense#17953, ##active#17922_alt#17931, ##active#17922_use_dense#17936, #D_new_new#17923, #D_prev#17921, #G_stored#17961, #G_stored#17974, #active#17922, D, G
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
    Finch.@finch_kernel function kernel_1b00fc04b0f043c3993ed6ab9b7a1ba5_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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

function kernel_1b00fc04b0f043c3993ed6ab9b7a1ba5(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_results = kernel_1b00fc04b0f043c3993ed6ab9b7a1ba5_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, v11, v12)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 28
# arguments: ##active#17922_use_dense#17936 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#17923_alt#17950 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17923_in_dense#17953 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#17922_alt#17931 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#17923 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17921 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#17961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17974 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#17922 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#17922_in_dense#17934 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#17923_alt#17950, ##D_new_new#17923_in_dense#17953, ##active#17922_alt#17931, ##active#17922_in_dense#17934, ##active#17922_use_dense#17936, #D_new_new#17923, #D_prev#17921, #G_stored#17961, #G_stored#17974, #active#17922, D, G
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
    Finch.@finch_kernel function kernel_3b205be9dd364bb5bd2bd336bff0a1a0_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v11,v0,v4,v5,v6,v7,v8,v9,v10
    end
end)

function kernel_3b205be9dd364bb5bd2bd336bff0a1a0(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_results = kernel_3b205be9dd364bb5bd2bd336bff0a1a0_scalars(glam_s_v0, v1, glam_s_v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, glam_s_v11)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 29
# arguments: #active#17922 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17921 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17923_alt#17950 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17923_in_dense#17953 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#17922_alt#17931 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#17922_in_dense#17934 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#17923 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#17961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17974 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#17924 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#17923_alt#17950, ##D_new_new#17923_in_dense#17953, ##active#17922_alt#17931, ##active#17922_in_dense#17934, #D_new_new#17923, #D_prev#17921, #G_stored#17961, #G_stored#17974, #active#17922, #changed#17924, D, G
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
    Finch.@finch_kernel function kernel_8d08c694c0104c5dbcd814814ddf9b8e_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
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

function kernel_8d08c694c0104c5dbcd814814ddf9b8e(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_results = kernel_8d08c694c0104c5dbcd814814ddf9b8e_scalars(v0, v1, v2, v3, glam_s_v4, v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, v10, glam_s_v11, v12, v13)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 30
# arguments: ##active#17922_alt#17931 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17921 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17923_alt#17950 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17923_in_dense#17953 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#17922_in_dense#17934 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#17923 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#17961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17974 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#17922 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#17924 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#17923_alt#17950, ##D_new_new#17923_in_dense#17953, ##active#17922_alt#17931, ##active#17922_in_dense#17934, #D_new_new#17923, #D_prev#17921, #G_stored#17961, #G_stored#17974, #active#17922, #changed#17924, D, G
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
    Finch.@finch_kernel function kernel_c23779d152ab44d0bcdd8b5096ca5642_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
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

function kernel_c23779d152ab44d0bcdd8b5096ca5642(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_results = kernel_c23779d152ab44d0bcdd8b5096ca5642_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, v9, v10, glam_s_v11, v12, v13)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 31
# arguments: ##active#17922_in_dense#17934 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#17923_in_dense#17953 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17922_in_alt#17949 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#17923_in_dense#17953, ##active#17922_in_alt#17949, D
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Scalar{false, Bool}(false)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_affd606e2e804a06acfc52352f95c882_scalars(v0,v1,v2,v3)
        v3 .= false
        v3[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v3,v2
    end
end)

function kernel_affd606e2e804a06acfc52352f95c882(v0, v1, v2, v3)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_results = kernel_affd606e2e804a06acfc52352f95c882_scalars(glam_s_v0, glam_s_v1, v2, glam_s_v3)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    return map(x -> x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 32
# arguments: ##D_new_new#17923_in_dense#17953 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17923_in_alt#17981 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#17923_in_alt#17981, D
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_cca7cb8c31af4bcf8ebc29339ab8da51_scalars(v0,v1,v2)
        v2 .= false
        v2[] <<Finch.initwrite(false)>>= !(v0[])
        return v2,v1
    end
end)

function kernel_cca7cb8c31af4bcf8ebc29339ab8da51(v0, v1, v2)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_results = kernel_cca7cb8c31af4bcf8ebc29339ab8da51_scalars(glam_s_v0, v1, glam_s_v2)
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
    local nS0, nG0, D_new, D, _active_17922, _D_prev_17921, __active_17922_nnz_count_17935, _init_arg_17929, _init_arg_17930, _D_new_new_17923, __D_new_new_17923_nnz_count_17954, _changed_17924, _init_arg_17932, _init_arg_17933, __active_17922_alt_17931, __active_17922_in_dense_17934, _init_arg_17951, _init_arg_17952, __D_new_new_17923_alt_17950, __D_new_new_17923_in_dense_17953, _G_stored_17961, _G_stored_17974, __D_new_new_17923_size_17956, __D_new_new_17923_size_17957, __active_17922_stored_17958, __active_17922_stored_17959, _G_size_17960, __D_new_new_17923_est_17962, __D_new_new_17923_use_dense_17955, __D_new_new_17923_stored_17963, __D_new_new_17923_stored_17964, __D_new_new_17923_size_17965, __D_new_new_17923_size_17966, __D_new_new_17923_to_sparse_17967, __D_new_new_17923_size_17969, __D_new_new_17923_size_17970, ___active_17922_alt_17931_size_17971, ___active_17922_alt_17931_stored_17972, _G_size_17973, __D_new_new_17923_est_17975, __D_new_new_17923_use_dense_17968, __D_new_new_17923_stored_17976, __D_new_new_17923_stored_17977, __D_new_new_17923_size_17978, __D_new_new_17923_size_17979, __D_new_new_17923_to_sparse_17980, __active_17922_size_17937, __active_17922_size_17938, _D_stored_17939, _D_stored_17940, __D_new_new_17923_stored_17941, __D_new_new_17923_stored_17942, __active_17922_est_17943, __active_17922_use_dense_17936, __active_17922_stored_17944, __active_17922_stored_17945, __active_17922_size_17946, __active_17922_size_17947, __active_17922_to_sparse_17948, __active_17922_in_alt_17949, __D_new_new_17923_in_alt_17981
    glam_args = (G, S, )
    nS0 = glam_size(S, 0)
    nG0 = glam_size(G, 0)
    D_new = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(nS0[]) * Int(nG0[]))), Int(nG0[])), Int(nS0[])))
    nG0 = glam_release!(nG0, glam_args)
    nS0 = glam_release!(nS0, glam_args)
    D = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(S, 0), finch_size(S, 1), ))
    _active_17922 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(S, 0), finch_size(S, 1), ))
    _D_prev_17921 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(S, 0), finch_size(S, 1), ))
    __active_17922_nnz_count_17935 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    (_D_prev_17921, _active_17922, D, D_new, G, __active_17922_nnz_count_17935, ) = kernel_e2d097a7b2434bb99f55ec0299fa55dd(S, D_new, G, D, _active_17922, _D_prev_17921, __active_17922_nnz_count_17935, finch_size(S, 0), finch_size(S, 1))
    _init_arg_17929 = glam_size(D_new, 0)
    _init_arg_17930 = glam_size(D_new, 1)
    D_new = glam_release!(D_new, glam_args)
    _D_new_new_17923 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_17929[]) * Int(_init_arg_17930[]))), Int(_init_arg_17930[])), Int(_init_arg_17929[])))
    _init_arg_17929 = glam_release!(_init_arg_17929, glam_args)
    _init_arg_17930 = glam_release!(_init_arg_17930, glam_args)
    __D_new_new_17923_nnz_count_17954 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    _changed_17924 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_D_new_new_17923, _D_prev_17921, _active_17922, _changed_17924, D, G, ) = kernel_88faba59c98a4d77b10f77ba05c20dc7(_D_new_new_17923, _D_prev_17921, _active_17922, D, G, _changed_17924)
    _init_arg_17932 = glam_size(_active_17922, 0)
    _init_arg_17933 = glam_size(_active_17922, 1)
    __active_17922_alt_17931 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_17932[]) * Int(_init_arg_17933[]))), Int(_init_arg_17933[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_17932[]) + 1)), zeros(Bool, Int(_init_arg_17932[]) * Int(_init_arg_17933[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_17932[])))
    _init_arg_17932 = glam_release!(_init_arg_17932, glam_args)
    _init_arg_17933 = glam_release!(_init_arg_17933, glam_args)
    __active_17922_in_dense_17934 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__active_17922_alt_17931, __active_17922_in_dense_17934, _D_new_new_17923, _D_prev_17921, _active_17922, _changed_17924, D, G, ) = kernel_ef98ac3abd764bfda816a05da981f516(__active_17922_alt_17931, _D_new_new_17923, _D_prev_17921, _active_17922, _changed_17924, D, G, __active_17922_in_dense_17934)
    _init_arg_17951 = glam_size(_D_new_new_17923, 0)
    _init_arg_17952 = glam_size(_D_new_new_17923, 1)
    __D_new_new_17923_alt_17950 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_17951[]) * Int(_init_arg_17952[]))), Int(_init_arg_17952[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_17951[]) + 1)), zeros(Bool, Int(_init_arg_17951[]) * Int(_init_arg_17952[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_17951[])))
    _init_arg_17951 = glam_release!(_init_arg_17951, glam_args)
    _init_arg_17952 = glam_release!(_init_arg_17952, glam_args)
    __D_new_new_17923_in_dense_17953 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__D_new_new_17923_alt_17950, __D_new_new_17923_in_dense_17953, __active_17922_alt_17931, __active_17922_in_dense_17934, _D_new_new_17923, _D_prev_17921, _active_17922, _changed_17924, D, G, ) = kernel_c3f879f3c9f84a3ab2bc7be526be876a(__D_new_new_17923_alt_17950, __active_17922_alt_17931, __active_17922_in_dense_17934, _D_new_new_17923, _D_prev_17921, _active_17922, _changed_17924, D, G, __D_new_new_17923_in_dense_17953)
    _G_stored_17961 = glam_dimension_size(G, 1)
    _G_stored_17974 = glam_dimension_size(G, 1)
    while _changed_17924[]
        _changed_17924 = glam_release!(_changed_17924, glam_args)
        __D_new_new_17923_in_dense_17953 = glam_release!(__D_new_new_17923_in_dense_17953, glam_args)
        if __active_17922_in_dense_17934[]
            __active_17922_in_dense_17934 = glam_release!(__active_17922_in_dense_17934, glam_args)
            __D_new_new_17923_size_17956 = glam_size(_D_new_new_17923, 0)
            __D_new_new_17923_size_17957 = glam_size(_D_new_new_17923, 1)
            __active_17922_stored_17958 = glam_nnz(_active_17922, __active_17922_nnz_count_17935, 0)
            __active_17922_stored_17959 = glam_nnz(_active_17922, __active_17922_nnz_count_17935, 1)
            _G_size_17960 = glam_size(G, 0)
            __D_new_new_17923_est_17962 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            __D_new_new_17923_use_dense_17955 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__D_new_new_17923_alt_17950, __D_new_new_17923_use_dense_17955, __active_17922_alt_17931, _D_new_new_17923, _D_prev_17921, _G_stored_17961, _G_stored_17974, _active_17922, D, G, ) = kernel_7f0cdb2d75744f9196122f313c1b1b58(__active_17922_stored_17958, __active_17922_stored_17959, _G_size_17960, _G_stored_17961, __D_new_new_17923_size_17956, __D_new_new_17923_size_17957, __D_new_new_17923_alt_17950, __active_17922_alt_17931, _D_new_new_17923, _D_prev_17921, _G_stored_17974, _active_17922, D, G, __D_new_new_17923_est_17962, __D_new_new_17923_use_dense_17955)
            __D_new_new_17923_est_17962 = glam_release!(__D_new_new_17923_est_17962, glam_args)
            __D_new_new_17923_size_17956 = glam_release!(__D_new_new_17923_size_17956, glam_args)
            __D_new_new_17923_size_17957 = glam_release!(__D_new_new_17923_size_17957, glam_args)
            __active_17922_stored_17958 = glam_release!(__active_17922_stored_17958, glam_args)
            __active_17922_stored_17959 = glam_release!(__active_17922_stored_17959, glam_args)
            _G_size_17960 = glam_release!(_G_size_17960, glam_args)
            if __D_new_new_17923_use_dense_17955[]
                __D_new_new_17923_nnz_count_17954 = glam_release!(__D_new_new_17923_nnz_count_17954, glam_args)
                _D_new_new_17923 = glam_release!(_D_new_new_17923, glam_args)
                _D_new_new_17923 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_active_17922, 0), finch_size(G, 1), ))
                __D_new_new_17923_nnz_count_17954 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__D_new_new_17923_alt_17950, __active_17922_alt_17931, _D_new_new_17923, _D_prev_17921, _G_stored_17961, _G_stored_17974, _active_17922, D, G, __D_new_new_17923_nnz_count_17954, ) = kernel_efb2565e51b841629ba682cf17941a86(_active_17922, G, __D_new_new_17923_alt_17950, __active_17922_alt_17931, _D_prev_17921, _G_stored_17961, _G_stored_17974, D, _D_new_new_17923, __D_new_new_17923_nnz_count_17954, finch_size(_active_17922, 0), finch_size(_active_17922, 1), finch_size(G, 1))
                __D_new_new_17923_use_dense_17955 = glam_release!(__D_new_new_17923_use_dense_17955, glam_args)
                __D_new_new_17923_stored_17963 = glam_nnz(_D_new_new_17923, __D_new_new_17923_nnz_count_17954, 0)
                __D_new_new_17923_stored_17964 = glam_nnz(_D_new_new_17923, __D_new_new_17923_nnz_count_17954, 1)
                __D_new_new_17923_size_17965 = glam_size(_D_new_new_17923, 0)
                __D_new_new_17923_size_17966 = glam_size(_D_new_new_17923, 1)
                __D_new_new_17923_use_dense_17955 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __D_new_new_17923_to_sparse_17967 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_new_new_17923_alt_17950, __D_new_new_17923_to_sparse_17967, __D_new_new_17923_use_dense_17955, __active_17922_alt_17931, _D_new_new_17923, _D_prev_17921, _G_stored_17961, _G_stored_17974, _active_17922, D, G, ) = kernel_9cfb3c0b147e41ce9ed9dac683b282d2(__D_new_new_17923_stored_17963, __D_new_new_17923_stored_17964, __D_new_new_17923_size_17965, __D_new_new_17923_size_17966, __D_new_new_17923_alt_17950, __active_17922_alt_17931, _D_new_new_17923, _D_prev_17921, _G_stored_17961, _G_stored_17974, _active_17922, D, G, __D_new_new_17923_use_dense_17955, __D_new_new_17923_to_sparse_17967)
                __D_new_new_17923_size_17965 = glam_release!(__D_new_new_17923_size_17965, glam_args)
                __D_new_new_17923_size_17966 = glam_release!(__D_new_new_17923_size_17966, glam_args)
                __D_new_new_17923_stored_17963 = glam_release!(__D_new_new_17923_stored_17963, glam_args)
                __D_new_new_17923_stored_17964 = glam_release!(__D_new_new_17923_stored_17964, glam_args)
                if __D_new_new_17923_to_sparse_17967[]
                    __D_new_new_17923_to_sparse_17967 = glam_release!(__D_new_new_17923_to_sparse_17967, glam_args)
                    __D_new_new_17923_alt_17950 = glam_release!(__D_new_new_17923_alt_17950, glam_args)
                    __D_new_new_17923_alt_17950 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_D_new_new_17923, 0), finch_size(_D_new_new_17923, 1), ))
                    (__D_new_new_17923_alt_17950, __D_new_new_17923_use_dense_17955, __active_17922_alt_17931, _D_new_new_17923, _D_prev_17921, _G_stored_17961, _G_stored_17974, _active_17922, D, G, ) = kernel_d897893fbd444312bc5260a1ba331146(_D_new_new_17923, __D_new_new_17923_use_dense_17955, __active_17922_alt_17931, _D_prev_17921, _G_stored_17961, _G_stored_17974, _active_17922, D, G, __D_new_new_17923_alt_17950, finch_size(_D_new_new_17923, 0), finch_size(_D_new_new_17923, 1))
                else
                    __D_new_new_17923_to_sparse_17967 = glam_release!(__D_new_new_17923_to_sparse_17967, glam_args)
                end
            else
                __D_new_new_17923_alt_17950 = glam_release!(__D_new_new_17923_alt_17950, glam_args)
                __D_new_new_17923_alt_17950 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_active_17922, 0), finch_size(G, 1), ))
                (__D_new_new_17923_alt_17950, __D_new_new_17923_use_dense_17955, __active_17922_alt_17931, _D_new_new_17923, _D_prev_17921, _G_stored_17961, _G_stored_17974, _active_17922, D, G, ) = kernel_3f53b99839294676bb09700ce429a8f8(_active_17922, G, __D_new_new_17923_use_dense_17955, __active_17922_alt_17931, _D_new_new_17923, _D_prev_17921, _G_stored_17961, _G_stored_17974, D, __D_new_new_17923_alt_17950, finch_size(_active_17922, 0), finch_size(_active_17922, 1), finch_size(G, 1))
            end
            __D_new_new_17923_in_dense_17953 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__D_new_new_17923_alt_17950, __D_new_new_17923_in_dense_17953, __active_17922_alt_17931, _D_new_new_17923, _D_prev_17921, _G_stored_17961, _G_stored_17974, _active_17922, D, G, ) = kernel_7aea8ab9aa53421d9ebaa1d2323fd226(__D_new_new_17923_use_dense_17955, __D_new_new_17923_alt_17950, __active_17922_alt_17931, _D_new_new_17923, _D_prev_17921, _G_stored_17961, _G_stored_17974, _active_17922, D, G, __D_new_new_17923_in_dense_17953)
            __D_new_new_17923_use_dense_17955 = glam_release!(__D_new_new_17923_use_dense_17955, glam_args)
        else
            __active_17922_in_dense_17934 = glam_release!(__active_17922_in_dense_17934, glam_args)
            __D_new_new_17923_size_17969 = glam_size(_D_new_new_17923, 0)
            __D_new_new_17923_size_17970 = glam_size(_D_new_new_17923, 1)
            ___active_17922_alt_17931_size_17971 = glam_size(__active_17922_alt_17931, 0)
            ___active_17922_alt_17931_stored_17972 = glam_dimension_size(__active_17922_alt_17931, 1)
            _G_size_17973 = glam_size(G, 0)
            __D_new_new_17923_est_17975 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            __D_new_new_17923_use_dense_17968 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__D_new_new_17923_alt_17950, __D_new_new_17923_use_dense_17968, __active_17922_alt_17931, _D_new_new_17923, _D_prev_17921, _G_stored_17961, _G_stored_17974, _active_17922, D, G, ) = kernel_ac3426f226be410bb0fa212c9979d049(___active_17922_alt_17931_size_17971, ___active_17922_alt_17931_stored_17972, _G_size_17973, _G_stored_17974, __D_new_new_17923_size_17969, __D_new_new_17923_size_17970, __D_new_new_17923_alt_17950, __active_17922_alt_17931, _D_new_new_17923, _D_prev_17921, _G_stored_17961, _active_17922, D, G, __D_new_new_17923_est_17975, __D_new_new_17923_use_dense_17968)
            ___active_17922_alt_17931_size_17971 = glam_release!(___active_17922_alt_17931_size_17971, glam_args)
            ___active_17922_alt_17931_stored_17972 = glam_release!(___active_17922_alt_17931_stored_17972, glam_args)
            __D_new_new_17923_est_17975 = glam_release!(__D_new_new_17923_est_17975, glam_args)
            __D_new_new_17923_size_17969 = glam_release!(__D_new_new_17923_size_17969, glam_args)
            __D_new_new_17923_size_17970 = glam_release!(__D_new_new_17923_size_17970, glam_args)
            _G_size_17973 = glam_release!(_G_size_17973, glam_args)
            if __D_new_new_17923_use_dense_17968[]
                __D_new_new_17923_nnz_count_17954 = glam_release!(__D_new_new_17923_nnz_count_17954, glam_args)
                _D_new_new_17923 = glam_release!(_D_new_new_17923, glam_args)
                _D_new_new_17923 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_17922_alt_17931, 0), finch_size(G, 1), ))
                __D_new_new_17923_nnz_count_17954 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__D_new_new_17923_alt_17950, __active_17922_alt_17931, _D_new_new_17923, _D_prev_17921, _G_stored_17961, _G_stored_17974, _active_17922, D, G, __D_new_new_17923_nnz_count_17954, ) = kernel_5241f986eddc42bcac0d4a16261a912f(__active_17922_alt_17931, G, __D_new_new_17923_alt_17950, _D_prev_17921, _G_stored_17961, _G_stored_17974, _active_17922, D, _D_new_new_17923, __D_new_new_17923_nnz_count_17954, finch_size(__active_17922_alt_17931, 0), finch_size(__active_17922_alt_17931, 1), finch_size(G, 1))
                __D_new_new_17923_use_dense_17968 = glam_release!(__D_new_new_17923_use_dense_17968, glam_args)
                __D_new_new_17923_stored_17976 = glam_nnz(_D_new_new_17923, __D_new_new_17923_nnz_count_17954, 0)
                __D_new_new_17923_stored_17977 = glam_nnz(_D_new_new_17923, __D_new_new_17923_nnz_count_17954, 1)
                __D_new_new_17923_size_17978 = glam_size(_D_new_new_17923, 0)
                __D_new_new_17923_size_17979 = glam_size(_D_new_new_17923, 1)
                __D_new_new_17923_use_dense_17968 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __D_new_new_17923_to_sparse_17980 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_new_new_17923_alt_17950, __D_new_new_17923_to_sparse_17980, __D_new_new_17923_use_dense_17968, __active_17922_alt_17931, _D_new_new_17923, _D_prev_17921, _G_stored_17961, _G_stored_17974, _active_17922, D, G, ) = kernel_9cfb3c0b147e41ce9ed9dac683b282d2(__D_new_new_17923_stored_17976, __D_new_new_17923_stored_17977, __D_new_new_17923_size_17978, __D_new_new_17923_size_17979, __D_new_new_17923_alt_17950, __active_17922_alt_17931, _D_new_new_17923, _D_prev_17921, _G_stored_17961, _G_stored_17974, _active_17922, D, G, __D_new_new_17923_use_dense_17968, __D_new_new_17923_to_sparse_17980)
                __D_new_new_17923_size_17978 = glam_release!(__D_new_new_17923_size_17978, glam_args)
                __D_new_new_17923_size_17979 = glam_release!(__D_new_new_17923_size_17979, glam_args)
                __D_new_new_17923_stored_17976 = glam_release!(__D_new_new_17923_stored_17976, glam_args)
                __D_new_new_17923_stored_17977 = glam_release!(__D_new_new_17923_stored_17977, glam_args)
                if __D_new_new_17923_to_sparse_17980[]
                    __D_new_new_17923_to_sparse_17980 = glam_release!(__D_new_new_17923_to_sparse_17980, glam_args)
                    __D_new_new_17923_alt_17950 = glam_release!(__D_new_new_17923_alt_17950, glam_args)
                    __D_new_new_17923_alt_17950 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_D_new_new_17923, 0), finch_size(_D_new_new_17923, 1), ))
                    (__D_new_new_17923_alt_17950, __D_new_new_17923_use_dense_17968, __active_17922_alt_17931, _D_new_new_17923, _D_prev_17921, _G_stored_17961, _G_stored_17974, _active_17922, D, G, ) = kernel_d897893fbd444312bc5260a1ba331146(_D_new_new_17923, __D_new_new_17923_use_dense_17968, __active_17922_alt_17931, _D_prev_17921, _G_stored_17961, _G_stored_17974, _active_17922, D, G, __D_new_new_17923_alt_17950, finch_size(_D_new_new_17923, 0), finch_size(_D_new_new_17923, 1))
                else
                    __D_new_new_17923_to_sparse_17980 = glam_release!(__D_new_new_17923_to_sparse_17980, glam_args)
                end
            else
                __D_new_new_17923_alt_17950 = glam_release!(__D_new_new_17923_alt_17950, glam_args)
                __D_new_new_17923_alt_17950 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(__active_17922_alt_17931, 0), finch_size(G, 1), ))
                (__D_new_new_17923_alt_17950, __D_new_new_17923_use_dense_17968, __active_17922_alt_17931, _D_new_new_17923, _D_prev_17921, _G_stored_17961, _G_stored_17974, _active_17922, D, G, ) = kernel_88dc914597994b0bb03413237b01151b(__active_17922_alt_17931, G, __D_new_new_17923_use_dense_17968, _D_new_new_17923, _D_prev_17921, _G_stored_17961, _G_stored_17974, _active_17922, D, __D_new_new_17923_alt_17950, finch_size(__active_17922_alt_17931, 0), finch_size(__active_17922_alt_17931, 1), finch_size(G, 1))
            end
            __D_new_new_17923_in_dense_17953 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__D_new_new_17923_alt_17950, __D_new_new_17923_in_dense_17953, __active_17922_alt_17931, _D_new_new_17923, _D_prev_17921, _G_stored_17961, _G_stored_17974, _active_17922, D, G, ) = kernel_7aea8ab9aa53421d9ebaa1d2323fd226(__D_new_new_17923_use_dense_17968, __D_new_new_17923_alt_17950, __active_17922_alt_17931, _D_new_new_17923, _D_prev_17921, _G_stored_17961, _G_stored_17974, _active_17922, D, G, __D_new_new_17923_in_dense_17953)
            __D_new_new_17923_use_dense_17968 = glam_release!(__D_new_new_17923_use_dense_17968, glam_args)
        end
        if __D_new_new_17923_in_dense_17953[]
            (__D_new_new_17923_alt_17950, __D_new_new_17923_in_dense_17953, __active_17922_alt_17931, _D_new_new_17923, _D_prev_17921, _G_stored_17961, _G_stored_17974, _active_17922, D, G, ) = kernel_425e92b85ef8479d9902445898d3b394(D, _D_new_new_17923, __D_new_new_17923_alt_17950, __D_new_new_17923_in_dense_17953, __active_17922_alt_17931, _D_prev_17921, _G_stored_17961, _G_stored_17974, _active_17922, G, finch_size(D, 0), finch_size(D, 1))
            __active_17922_size_17937 = glam_size(_active_17922, 0)
            __active_17922_size_17938 = glam_size(_active_17922, 1)
            _D_stored_17939 = glam_dimension_size(D, 0)
            _D_stored_17940 = glam_dimension_size(D, 1)
            __D_new_new_17923_stored_17941 = glam_nnz(_D_new_new_17923, __D_new_new_17923_nnz_count_17954, 0)
            __D_new_new_17923_stored_17942 = glam_nnz(_D_new_new_17923, __D_new_new_17923_nnz_count_17954, 1)
            __active_17922_est_17943 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            __active_17922_use_dense_17936 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__D_new_new_17923_alt_17950, __D_new_new_17923_in_dense_17953, __active_17922_alt_17931, __active_17922_use_dense_17936, _D_new_new_17923, _D_prev_17921, _G_stored_17961, _G_stored_17974, _active_17922, D, G, ) = kernel_dcb58bdb15f84fa69f6d4b6a1b863562(_D_stored_17939, _D_stored_17940, __D_new_new_17923_stored_17941, __D_new_new_17923_stored_17942, __active_17922_size_17937, __active_17922_size_17938, __D_new_new_17923_alt_17950, __D_new_new_17923_in_dense_17953, __active_17922_alt_17931, _D_new_new_17923, _D_prev_17921, _G_stored_17961, _G_stored_17974, _active_17922, D, G, __active_17922_est_17943, __active_17922_use_dense_17936)
            __D_new_new_17923_stored_17941 = glam_release!(__D_new_new_17923_stored_17941, glam_args)
            __D_new_new_17923_stored_17942 = glam_release!(__D_new_new_17923_stored_17942, glam_args)
            __active_17922_est_17943 = glam_release!(__active_17922_est_17943, glam_args)
            __active_17922_size_17937 = glam_release!(__active_17922_size_17937, glam_args)
            __active_17922_size_17938 = glam_release!(__active_17922_size_17938, glam_args)
            _D_stored_17939 = glam_release!(_D_stored_17939, glam_args)
            _D_stored_17940 = glam_release!(_D_stored_17940, glam_args)
            if __active_17922_use_dense_17936[]
                __active_17922_nnz_count_17935 = glam_release!(__active_17922_nnz_count_17935, glam_args)
                _active_17922 = glam_release!(_active_17922, glam_args)
                _active_17922 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_new_new_17923, 0), finch_size(_D_new_new_17923, 1), ))
                __active_17922_nnz_count_17935 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__D_new_new_17923_alt_17950, __D_new_new_17923_in_dense_17953, __active_17922_alt_17931, _D_new_new_17923, _D_prev_17921, _G_stored_17961, _G_stored_17974, _active_17922, D, G, __active_17922_nnz_count_17935, ) = kernel_de8517d45fc4462686eb5de4c7a37e8e(_D_new_new_17923, _D_prev_17921, D, __D_new_new_17923_alt_17950, __D_new_new_17923_in_dense_17953, __active_17922_alt_17931, _G_stored_17961, _G_stored_17974, G, _active_17922, __active_17922_nnz_count_17935, finch_size(_D_new_new_17923, 0), finch_size(_D_new_new_17923, 1))
                __active_17922_use_dense_17936 = glam_release!(__active_17922_use_dense_17936, glam_args)
                __active_17922_stored_17944 = glam_nnz(_active_17922, __active_17922_nnz_count_17935, 0)
                __active_17922_stored_17945 = glam_nnz(_active_17922, __active_17922_nnz_count_17935, 1)
                __active_17922_size_17946 = glam_size(_active_17922, 0)
                __active_17922_size_17947 = glam_size(_active_17922, 1)
                __active_17922_use_dense_17936 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __active_17922_to_sparse_17948 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_new_new_17923_alt_17950, __D_new_new_17923_in_dense_17953, __active_17922_alt_17931, __active_17922_to_sparse_17948, __active_17922_use_dense_17936, _D_new_new_17923, _D_prev_17921, _G_stored_17961, _G_stored_17974, _active_17922, D, G, ) = kernel_a42d443f2fb14da2b82aa4bf377e36e8(__active_17922_stored_17944, __active_17922_stored_17945, __active_17922_size_17946, __active_17922_size_17947, __D_new_new_17923_alt_17950, __D_new_new_17923_in_dense_17953, __active_17922_alt_17931, _D_new_new_17923, _D_prev_17921, _G_stored_17961, _G_stored_17974, _active_17922, D, G, __active_17922_use_dense_17936, __active_17922_to_sparse_17948)
                __active_17922_size_17946 = glam_release!(__active_17922_size_17946, glam_args)
                __active_17922_size_17947 = glam_release!(__active_17922_size_17947, glam_args)
                __active_17922_stored_17944 = glam_release!(__active_17922_stored_17944, glam_args)
                __active_17922_stored_17945 = glam_release!(__active_17922_stored_17945, glam_args)
                if __active_17922_to_sparse_17948[]
                    __active_17922_to_sparse_17948 = glam_release!(__active_17922_to_sparse_17948, glam_args)
                    __active_17922_alt_17931 = glam_release!(__active_17922_alt_17931, glam_args)
                    __active_17922_alt_17931 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_active_17922, 0), finch_size(_active_17922, 1), ))
                    (__D_new_new_17923_alt_17950, __D_new_new_17923_in_dense_17953, __active_17922_alt_17931, __active_17922_use_dense_17936, _D_new_new_17923, _D_prev_17921, _G_stored_17961, _G_stored_17974, _active_17922, D, G, ) = kernel_692acdb9f1fc43e7b4de60f650b9a2a7(_active_17922, __D_new_new_17923_alt_17950, __D_new_new_17923_in_dense_17953, __active_17922_use_dense_17936, _D_new_new_17923, _D_prev_17921, _G_stored_17961, _G_stored_17974, D, G, __active_17922_alt_17931, finch_size(_active_17922, 0), finch_size(_active_17922, 1))
                else
                    __active_17922_to_sparse_17948 = glam_release!(__active_17922_to_sparse_17948, glam_args)
                end
            else
                __active_17922_alt_17931 = glam_release!(__active_17922_alt_17931, glam_args)
                __active_17922_alt_17931 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_D_new_new_17923, 0), finch_size(_D_new_new_17923, 1), ))
                (__D_new_new_17923_alt_17950, __D_new_new_17923_in_dense_17953, __active_17922_alt_17931, __active_17922_use_dense_17936, _D_new_new_17923, _D_prev_17921, _G_stored_17961, _G_stored_17974, _active_17922, D, G, ) = kernel_a802237e6897428c9b94325dc08c0184(_D_new_new_17923, _D_prev_17921, D, __D_new_new_17923_alt_17950, __D_new_new_17923_in_dense_17953, __active_17922_use_dense_17936, _G_stored_17961, _G_stored_17974, _active_17922, G, __active_17922_alt_17931, finch_size(_D_new_new_17923, 0), finch_size(_D_new_new_17923, 1))
            end
        else
            (__D_new_new_17923_alt_17950, __D_new_new_17923_in_dense_17953, __active_17922_alt_17931, _D_new_new_17923, _D_prev_17921, _G_stored_17961, _G_stored_17974, _active_17922, D, G, ) = kernel_0bbde16193034c2bbacc61570435e957(D, __D_new_new_17923_alt_17950, __D_new_new_17923_in_dense_17953, __active_17922_alt_17931, _D_new_new_17923, _D_prev_17921, _G_stored_17961, _G_stored_17974, _active_17922, G, finch_size(D, 0), finch_size(D, 1))
            __active_17922_size_17937 = glam_size(_active_17922, 0)
            __active_17922_size_17938 = glam_size(_active_17922, 1)
            _D_stored_17939 = glam_dimension_size(D, 0)
            _D_stored_17940 = glam_dimension_size(D, 1)
            __D_new_new_17923_stored_17941 = glam_dimension_size(__D_new_new_17923_alt_17950, 0)
            __D_new_new_17923_stored_17942 = glam_dimension_size(__D_new_new_17923_alt_17950, 1)
            __active_17922_est_17943 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            __active_17922_use_dense_17936 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__D_new_new_17923_alt_17950, __D_new_new_17923_in_dense_17953, __active_17922_alt_17931, __active_17922_use_dense_17936, _D_new_new_17923, _D_prev_17921, _G_stored_17961, _G_stored_17974, _active_17922, D, G, ) = kernel_dcb58bdb15f84fa69f6d4b6a1b863562(_D_stored_17939, _D_stored_17940, __D_new_new_17923_stored_17941, __D_new_new_17923_stored_17942, __active_17922_size_17937, __active_17922_size_17938, __D_new_new_17923_alt_17950, __D_new_new_17923_in_dense_17953, __active_17922_alt_17931, _D_new_new_17923, _D_prev_17921, _G_stored_17961, _G_stored_17974, _active_17922, D, G, __active_17922_est_17943, __active_17922_use_dense_17936)
            __D_new_new_17923_stored_17941 = glam_release!(__D_new_new_17923_stored_17941, glam_args)
            __D_new_new_17923_stored_17942 = glam_release!(__D_new_new_17923_stored_17942, glam_args)
            __active_17922_est_17943 = glam_release!(__active_17922_est_17943, glam_args)
            __active_17922_size_17937 = glam_release!(__active_17922_size_17937, glam_args)
            __active_17922_size_17938 = glam_release!(__active_17922_size_17938, glam_args)
            _D_stored_17939 = glam_release!(_D_stored_17939, glam_args)
            _D_stored_17940 = glam_release!(_D_stored_17940, glam_args)
            if __active_17922_use_dense_17936[]
                __active_17922_nnz_count_17935 = glam_release!(__active_17922_nnz_count_17935, glam_args)
                _active_17922 = glam_release!(_active_17922, glam_args)
                _active_17922 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__D_new_new_17923_alt_17950, 0), finch_size(__D_new_new_17923_alt_17950, 1), ))
                __active_17922_nnz_count_17935 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__D_new_new_17923_alt_17950, __D_new_new_17923_in_dense_17953, __active_17922_alt_17931, _D_new_new_17923, _D_prev_17921, _G_stored_17961, _G_stored_17974, _active_17922, D, G, __active_17922_nnz_count_17935, ) = kernel_7253bdddb54048ceb1f836d7d176c15b(__D_new_new_17923_alt_17950, _D_prev_17921, D, __D_new_new_17923_in_dense_17953, __active_17922_alt_17931, _D_new_new_17923, _G_stored_17961, _G_stored_17974, G, _active_17922, __active_17922_nnz_count_17935, finch_size(__D_new_new_17923_alt_17950, 0), finch_size(__D_new_new_17923_alt_17950, 1))
                __active_17922_use_dense_17936 = glam_release!(__active_17922_use_dense_17936, glam_args)
                __active_17922_stored_17944 = glam_nnz(_active_17922, __active_17922_nnz_count_17935, 0)
                __active_17922_stored_17945 = glam_nnz(_active_17922, __active_17922_nnz_count_17935, 1)
                __active_17922_size_17946 = glam_size(_active_17922, 0)
                __active_17922_size_17947 = glam_size(_active_17922, 1)
                __active_17922_use_dense_17936 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __active_17922_to_sparse_17948 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_new_new_17923_alt_17950, __D_new_new_17923_in_dense_17953, __active_17922_alt_17931, __active_17922_to_sparse_17948, __active_17922_use_dense_17936, _D_new_new_17923, _D_prev_17921, _G_stored_17961, _G_stored_17974, _active_17922, D, G, ) = kernel_a42d443f2fb14da2b82aa4bf377e36e8(__active_17922_stored_17944, __active_17922_stored_17945, __active_17922_size_17946, __active_17922_size_17947, __D_new_new_17923_alt_17950, __D_new_new_17923_in_dense_17953, __active_17922_alt_17931, _D_new_new_17923, _D_prev_17921, _G_stored_17961, _G_stored_17974, _active_17922, D, G, __active_17922_use_dense_17936, __active_17922_to_sparse_17948)
                __active_17922_size_17946 = glam_release!(__active_17922_size_17946, glam_args)
                __active_17922_size_17947 = glam_release!(__active_17922_size_17947, glam_args)
                __active_17922_stored_17944 = glam_release!(__active_17922_stored_17944, glam_args)
                __active_17922_stored_17945 = glam_release!(__active_17922_stored_17945, glam_args)
                if __active_17922_to_sparse_17948[]
                    __active_17922_to_sparse_17948 = glam_release!(__active_17922_to_sparse_17948, glam_args)
                    __active_17922_alt_17931 = glam_release!(__active_17922_alt_17931, glam_args)
                    __active_17922_alt_17931 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_active_17922, 0), finch_size(_active_17922, 1), ))
                    (__D_new_new_17923_alt_17950, __D_new_new_17923_in_dense_17953, __active_17922_alt_17931, __active_17922_use_dense_17936, _D_new_new_17923, _D_prev_17921, _G_stored_17961, _G_stored_17974, _active_17922, D, G, ) = kernel_692acdb9f1fc43e7b4de60f650b9a2a7(_active_17922, __D_new_new_17923_alt_17950, __D_new_new_17923_in_dense_17953, __active_17922_use_dense_17936, _D_new_new_17923, _D_prev_17921, _G_stored_17961, _G_stored_17974, D, G, __active_17922_alt_17931, finch_size(_active_17922, 0), finch_size(_active_17922, 1))
                else
                    __active_17922_to_sparse_17948 = glam_release!(__active_17922_to_sparse_17948, glam_args)
                end
            else
                __active_17922_alt_17931 = glam_release!(__active_17922_alt_17931, glam_args)
                __active_17922_alt_17931 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(__D_new_new_17923_alt_17950, 0), finch_size(__D_new_new_17923_alt_17950, 1), ))
                (__D_new_new_17923_alt_17950, __D_new_new_17923_in_dense_17953, __active_17922_alt_17931, __active_17922_use_dense_17936, _D_new_new_17923, _D_prev_17921, _G_stored_17961, _G_stored_17974, _active_17922, D, G, ) = kernel_1b00fc04b0f043c3993ed6ab9b7a1ba5(__D_new_new_17923_alt_17950, _D_prev_17921, D, __D_new_new_17923_in_dense_17953, __active_17922_use_dense_17936, _D_new_new_17923, _G_stored_17961, _G_stored_17974, _active_17922, G, __active_17922_alt_17931, finch_size(__D_new_new_17923_alt_17950, 0), finch_size(__D_new_new_17923_alt_17950, 1))
            end
        end
        __active_17922_in_dense_17934 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (__D_new_new_17923_alt_17950, __D_new_new_17923_in_dense_17953, __active_17922_alt_17931, __active_17922_in_dense_17934, __active_17922_use_dense_17936, _D_new_new_17923, _D_prev_17921, _G_stored_17961, _G_stored_17974, _active_17922, D, G, ) = kernel_3b205be9dd364bb5bd2bd336bff0a1a0(__active_17922_use_dense_17936, __D_new_new_17923_alt_17950, __D_new_new_17923_in_dense_17953, __active_17922_alt_17931, _D_new_new_17923, _D_prev_17921, _G_stored_17961, _G_stored_17974, _active_17922, D, G, __active_17922_in_dense_17934)
        if __active_17922_use_dense_17936[]
            __active_17922_use_dense_17936 = glam_release!(__active_17922_use_dense_17936, glam_args)
            _changed_17924 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__D_new_new_17923_alt_17950, __D_new_new_17923_in_dense_17953, __active_17922_alt_17931, __active_17922_in_dense_17934, _D_new_new_17923, _D_prev_17921, _G_stored_17961, _G_stored_17974, _active_17922, _changed_17924, D, G, ) = kernel_8d08c694c0104c5dbcd814814ddf9b8e(_active_17922, D, _D_prev_17921, __D_new_new_17923_alt_17950, __D_new_new_17923_in_dense_17953, __active_17922_alt_17931, __active_17922_in_dense_17934, _D_new_new_17923, _G_stored_17961, _G_stored_17974, G, _changed_17924, finch_size(_active_17922, 0), finch_size(_active_17922, 1))
        else
            __active_17922_use_dense_17936 = glam_release!(__active_17922_use_dense_17936, glam_args)
            _changed_17924 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__D_new_new_17923_alt_17950, __D_new_new_17923_in_dense_17953, __active_17922_alt_17931, __active_17922_in_dense_17934, _D_new_new_17923, _D_prev_17921, _G_stored_17961, _G_stored_17974, _active_17922, _changed_17924, D, G, ) = kernel_c23779d152ab44d0bcdd8b5096ca5642(__active_17922_alt_17931, D, _D_prev_17921, __D_new_new_17923_alt_17950, __D_new_new_17923_in_dense_17953, __active_17922_in_dense_17934, _D_new_new_17923, _G_stored_17961, _G_stored_17974, _active_17922, G, _changed_17924, finch_size(__active_17922_alt_17931, 0), finch_size(__active_17922_alt_17931, 1))
        end
    end
    _changed_17924 = glam_release!(_changed_17924, glam_args)
    __active_17922_in_alt_17949 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__D_new_new_17923_in_dense_17953, __active_17922_in_alt_17949, D, ) = kernel_affd606e2e804a06acfc52352f95c882(__active_17922_in_dense_17934, __D_new_new_17923_in_dense_17953, D, __active_17922_in_alt_17949)
    __D_new_new_17923_alt_17950 = glam_release!(__D_new_new_17923_alt_17950, glam_args)
    __D_new_new_17923_nnz_count_17954 = glam_release!(__D_new_new_17923_nnz_count_17954, glam_args)
    __active_17922_alt_17931 = glam_release!(__active_17922_alt_17931, glam_args)
    __active_17922_in_dense_17934 = glam_release!(__active_17922_in_dense_17934, glam_args)
    __active_17922_nnz_count_17935 = glam_release!(__active_17922_nnz_count_17935, glam_args)
    _D_new_new_17923 = glam_release!(_D_new_new_17923, glam_args)
    _D_prev_17921 = glam_release!(_D_prev_17921, glam_args)
    _G_stored_17961 = glam_release!(_G_stored_17961, glam_args)
    _G_stored_17974 = glam_release!(_G_stored_17974, glam_args)
    _active_17922 = glam_release!(_active_17922, glam_args)
    if __active_17922_in_alt_17949[]
        __active_17922_in_alt_17949 = glam_release!(__active_17922_in_alt_17949, glam_args)
    else
        __active_17922_in_alt_17949 = glam_release!(__active_17922_in_alt_17949, glam_args)
    end
    __D_new_new_17923_in_alt_17981 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__D_new_new_17923_in_alt_17981, D, ) = kernel_cca7cb8c31af4bcf8ebc29339ab8da51(__D_new_new_17923_in_dense_17953, D, __D_new_new_17923_in_alt_17981)
    __D_new_new_17923_in_dense_17953 = glam_release!(__D_new_new_17923_in_dense_17953, glam_args)
    if __D_new_new_17923_in_alt_17981[]
        __D_new_new_17923_in_alt_17981 = glam_release!(__D_new_new_17923_in_alt_17981, glam_args)
    else
        __D_new_new_17923_in_alt_17981 = glam_release!(__D_new_new_17923_in_alt_17981, glam_args)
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
