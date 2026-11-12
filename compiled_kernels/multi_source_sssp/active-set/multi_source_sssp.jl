module Glam_multi_source_sssp

using Finch

const GLAM_ARG_NAMES = ("G", "S", )

first_arg(x, y...) = x
# Python modes count from the last Julia axis, starting at 0.
finch_size(t, mode) = size(t)[length(size(t)) - mode]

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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = 1
        v4 = 1
    Finch.@finch_kernel function kernel_e1b35aa16e0e4f76beb5fcc8c66e0de3(v0,v1,v2,v3,v4)
        v2 .= Inf
        for v9 = 1:v3
            for v10 = 1:v4
                v2[v10,v9] <<Finch.initwrite(Inf)>>= ifelse(v0[v10,v9],0.0,Inf)
            end
        end
        return v2,v1
    end
end)

# block kernel 1
# arguments: #init_arg#16500 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#16501 :: FiberTensorFType(ElementLevelFType(fv=0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#16498 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #changed#16498, #init_arg#16500, #init_arg#16501, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_20288bd67a1140acbec8fae2e026e74d(v0,v1,v2,v3,v4)
        v4[] := true
        return v4,v0,v1,v2,v3
    end
end)

# block kernel 2
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #init_arg#16500 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#16501 :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#16499 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#16502 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: #D_prev#16499, #D_prev#16502, #init_arg#16500, #init_arg#16501, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = 1
        v7 = 1
    Finch.@finch_kernel function kernel_bce32328d1e9429eb662daad150e4982(v0,v1,v2,v3,v4,v5,v6,v7)
        v4 .= Inf
        v5 .= Inf
        for v14 = 1:v6
            for v15 = 1:v7
                let v16 = v0[v15,v14]
                    v4[v15,v14] <<Finch.initwrite(Inf)>>= v16
                    v5[v15,v14] <<Finch.initwrite(Inf)>>= v16
                end
            end
        end
        return v4,v5,v1,v2,v0,v3
    end
end)

# block kernel 3
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#16499 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#16502 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#16503 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #changed#16498 :: FiberTensorFType(ElementLevelFType(fv=False)), ##changed#16498_local#16610 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: #D_prev#16502, #active#16503, #changed#16498, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Scalar{false, Bool}(false)
        v8 = 1
        v9 = 1
    Finch.@finch_kernel function kernel_90382baef44e42c884e544f1aeeb7f3c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v5 .= Inf
        for v20 = 1:v8
            for v21 = 1:v9
                let v22 = v0[v21,v20]
                    if !isequal(v22,Inf)
                        for v23 = 1:v9
                            v5[v23,v20] <<min>>= (v22 + v1[v23,v21])
                        end
                    end
                end
            end
        end
        for v24 = 1:v8
            for v25 = 1:v9
                v0[v25,v24] <<min>>= v5[v25,v24]
            end
        end
        v7 .= false
        for v26 = 1:v8
            for v27 = 1:v9
                v7[] |= !isequal(v0[v27,v26],v2[v27,v26])
            end
        end
        v6 .= false
        v6[] := v7[]
        return v3,v4,v6,v0,v1
    end
end)

# block kernel 4
# arguments: ##active#16503_alt#16508 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#16502 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#16503 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #changed#16498 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#16503_in_dense#16511 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#16503_alt#16508, ##active#16503_in_dense#16511, #D_prev#16502, #active#16503, #changed#16498, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_fd135c7b55d242ae8bf0e53aec863d78(v0,v1,v2,v3,v4,v5,v6)
        v6[] := true
        return v0,v6,v1,v2,v3,v4,v5
    end
end)

# block kernel 5
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16503_alt#16508 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#16502 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#16503 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#16499 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#16503_alt#16508, #D_prev#16499, #D_prev#16502, #active#16503, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = 1
        v7 = 1
    Finch.@finch_kernel function kernel_1e8412bb98b442e2b450261c67f8ab8f(v0,v1,v2,v3,v4,v5,v6,v7)
        v5 .= Inf
        for v18 = 1:v6
            for v19 = 1:v7
                v5[v19,v18] <<Finch.initwrite(Inf)>>= v0[v19,v18]
            end
        end
        return v1,v5,v2,v3,v0,v4
    end
end)

# block kernel 6
# arguments: #D_stored#16516 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_stored#16517 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#16503_size#16514 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#16503_size#16515 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#16503_alt#16508 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#16499 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#16502 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#16503 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#16503_est#16518 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#16503_use_dense#16513 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#16503_alt#16508, ##active#16503_use_dense#16513, #D_prev#16499, #D_prev#16502, #active#16503, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_28ab2c7c242649d3b046cdb32737de21(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v10[] := min((v0[] * v1[]),(v2[] * v3[]))
        v11[] := (v10[] > (0.04 * (v2[] * v3[])))
        return v4,v11,v5,v6,v7,v8,v9
    end
end)

# block kernel 7
# arguments: #D_prev#16502 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16503_alt#16508 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#16499 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16503 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16503_nnz_count#16512 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#16503_nnz_count#16512_local#16735 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##active#16503_alt#16508, #D_prev#16499, #D_prev#16502, #active#16503, D, G, ##active#16503_nnz_count#16512
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = 1
        v9 = 1
    Finch.@finch_kernel function kernel_56516c3beba14a51a691f366e8df07af(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v5 .= Inf
        v7 .= 0
        for v20 = 1:v8
            for v21 = 1:v9
                let v22 = v1[v21,v20]
                    let v23 = v0[v21,v20]
                        v5[v21,v20] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v23,v22),v22,Inf)
                        v7[] += !isequal(ifelse(!isequal(v23,v22),v22,Inf),Inf)
                    end
                end
            end
        end
        v6 .= 0
        v6[] := v7[]
        return v2,v3,v0,v5,v1,v4,v6
    end
end)

# block kernel 8
# arguments: ##active#16503_stored#16519 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#16503_stored#16520 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#16503_size#16521 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#16503_size#16522 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#16503_alt#16508 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#16499 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#16502 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#16503 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#16503_use_dense#16513 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#16503_to_sparse#16523 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#16503_alt#16508, ##active#16503_to_sparse#16523, ##active#16503_use_dense#16513, #D_prev#16499, #D_prev#16502, #active#16503, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_cffb7ac638e84f2e9370343b797f6887(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v10[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= !(v10[])
        return v4,v11,v10,v5,v6,v7,v8,v9
    end
end)

# block kernel 9
# arguments: #active#16503 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16503_use_dense#16513 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#16499 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#16502 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#16503_alt#16508 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#16503_alt#16508, ##active#16503_use_dense#16513, #D_prev#16499, #D_prev#16502, #active#16503, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = 1
        v8 = 1
    Finch.@finch_kernel function kernel_b695b37601494e6b8eda88070fcd75a7(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v6 .= Inf
        for v19 = 1:v7
            for v20 = 1:v8
                let v21 = v0[v20,v19]
                    if !isequal(v21,Inf)
                        v6[v20,v19] <<Finch.initwrite(Inf)>>= v21
                    end
                end
            end
        end
        return v6,v1,v2,v3,v0,v4,v5
    end
end)

# block kernel 10
# arguments: #D_prev#16502 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16503_use_dense#16513 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#16499 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#16503 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#16503_alt#16508 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#16503_alt#16508, ##active#16503_use_dense#16513, #D_prev#16499, #D_prev#16502, #active#16503, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = 1
        v8 = 1
    Finch.@finch_kernel function kernel_806102cc30e841c48c9696d53213c419(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v6 .= Inf
        for v19 = 1:v7
            for v20 = 1:v8
                let v21 = v1[v20,v19]
                    let v22 = v0[v20,v19]
                        if !isequal(ifelse(!isequal(v22,v21),v21,Inf),Inf)
                            v6[v20,v19] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v22,v21),v21,Inf)
                        end
                    end
                end
            end
        end
        return v6,v2,v3,v0,v4,v1,v5
    end
end)

# block kernel 11
# arguments: ##active#16503_use_dense#16513 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#16503_alt#16508 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#16499 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#16502 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#16503 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#16503_in_dense#16511 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#16503_alt#16508, ##active#16503_in_dense#16511, ##active#16503_use_dense#16513, #D_prev#16499, #D_prev#16502, #active#16503, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_973cfd97a0b54ae48ed25a0b86a9c29d(v0,v1,v2,v3,v4,v5,v6,v7)
        v7 .= false
        v7[] <<Finch.initwrite(false)>>= v0[]
        return v1,v7,v0,v2,v3,v4,v5,v6
    end
end)

# block kernel 12
# arguments: #active#16503 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#16502 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#16503_alt#16508 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#16503_in_dense#16511 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#16499 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#16503_alt#16508, ##active#16503_in_dense#16511, #D_prev#16499, #D_prev#16502, #active#16503, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = 1
        v9 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_5232834805fb49468310bc4cbe7f1f11(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v15)
        v7 .= Inf
        for v22 = 1:v8
            for v23 = 1:v9
                let v24 = v0[v23,v22]
                    if !isequal(v24,Inf)
                        v2[v23,v22] := v1[v23,v22]
                    end
                    if !isequal(v24,Inf)
                        for v25 = 1:v15
                            v7[v25,v22] <<min>>= (v24 + v3[v25,v23])
                        end
                    end
                end
            end
        end
        return v4,v5,v6,v2,v0,v1,v7,v3
    end
end)

# block kernel 13
# arguments: ##active#16503_alt#16508 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#16502 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#16503_in_dense#16511 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#16499 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#16503 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#16503_alt#16508, ##active#16503_in_dense#16511, #D_prev#16499, #D_prev#16502, #active#16503, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = 1
        v9 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_d1061203976f486a99830f97e79be6a2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v15)
        v7 .= Inf
        for v22 = 1:v8
            for v23 = 1:v9
                let v24 = v0[v23,v22]
                    if !isequal(v24,Inf)
                        v2[v23,v22] := v1[v23,v22]
                    end
                    if !isequal(v24,Inf)
                        for v25 = 1:v15
                            v7[v25,v22] <<min>>= (v24 + v3[v25,v23])
                        end
                    end
                end
            end
        end
        return v0,v4,v5,v2,v6,v1,v7,v3
    end
end)

# block kernel 14
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#16499 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16503_alt#16508 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#16503_in_dense#16511 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#16502 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#16503 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#16498 :: FiberTensorFType(ElementLevelFType(fv=False)), ##changed#16498_local#16964 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##active#16503_alt#16508, ##active#16503_in_dense#16511, #D_prev#16502, #active#16503, #changed#16498, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Scalar{false, Bool}(false)
        v10 = 1
        v11 = 1
    Finch.@finch_kernel function kernel_74e1b19f51844319a327cd171cf5b27e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        for v24 = 1:v10
            for v25 = 1:v11
                v0[v25,v24] <<min>>= v1[v25,v24]
            end
        end
        v9 .= false
        for v26 = 1:v10
            for v27 = 1:v11
                v9[] |= !isequal(v0[v27,v26],v2[v27,v26])
            end
        end
        v8 .= false
        v8[] := v9[]
        return v3,v4,v5,v6,v8,v0,v7
    end
end)

# block kernel 15
# arguments: ##active#16503_in_dense#16511 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16503_in_alt#16524 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#16503_in_alt#16524, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_5f06a93b99f54e2f8547d62d3e2fbb52(v0,v1,v2)
        v2 .= false
        v2[] <<Finch.initwrite(false)>>= !(v0[])
        return v2,v1
    end
end)

glam_alloc_1(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Vector{Float64}(undef, d1 * d2)), d2), d1))
const GLAM_POOL_1 = glam_pool(typeof(glam_alloc_1(1, 1)))
glam_alloc_2() = Finch.Tensor(Finch.ElementLevel(false, Vector{Bool}(undef, 1)))
const GLAM_POOL_2 = glam_pool(typeof(glam_alloc_2()))
glam_alloc_3() = Finch.Tensor(Finch.ElementLevel(0.0, Vector{Float64}(undef, 1)))
const GLAM_POOL_3 = glam_pool(typeof(glam_alloc_3()))
glam_alloc_4() = Finch.Tensor(Finch.ElementLevel(0, Vector{Int64}(undef, 1)))
const GLAM_POOL_4 = glam_pool(typeof(glam_alloc_4()))
glam_alloc_5(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), d1 * d2)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), zeros(Bool, d1 * d2), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_5 = glam_pool(typeof(glam_alloc_5(1, 1)))

function multi_source_sssp(G, S)
    local D, _init_arg_16500, _init_arg_16501, _changed_16498, _D_prev_16499, _D_prev_16502, _active_16503, __active_16503_nnz_count_16512, D_new, __changed_16498_local_16610, _init_arg_16509, _init_arg_16510, __active_16503_alt_16508, __active_16503_in_dense_16511, __active_16503_size_16514, __active_16503_size_16515, _D_stored_16516, _D_stored_16517, __active_16503_est_16518, __active_16503_use_dense_16513, ___active_16503_nnz_count_16512_local_16735, __active_16503_stored_16519, __active_16503_stored_16520, __active_16503_size_16521, __active_16503_size_16522, __active_16503_to_sparse_16523, __changed_16498_local_16964, __active_16503_in_alt_16524
    glam_args = (G, S, )
    D = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(S, 0), finch_size(S, 1), ))
    (D, G, ) = kernel_e1b35aa16e0e4f76beb5fcc8c66e0de3(S, G, D, finch_size(S, 0), finch_size(S, 1))
    _init_arg_16500 = glam_size(D, 0)
    _init_arg_16501 = glam_size(D, 1)
    _changed_16498 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    (_changed_16498, _init_arg_16500, _init_arg_16501, D, G, ) = kernel_20288bd67a1140acbec8fae2e026e74d(_init_arg_16500, _init_arg_16501, D, G, _changed_16498)
    while _changed_16498[]
        _changed_16498 = glam_release!(_changed_16498, glam_args)
        _D_prev_16499 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
        _D_prev_16502 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
        (_D_prev_16499, _D_prev_16502, _init_arg_16500, _init_arg_16501, D, G, ) = kernel_bce32328d1e9429eb662daad150e4982(D, _init_arg_16500, _init_arg_16501, G, _D_prev_16499, _D_prev_16502, finch_size(D, 0), finch_size(D, 1))
        _active_16503 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_16500[]) * Int(_init_arg_16501[]))), Int(_init_arg_16501[])), Int(_init_arg_16500[])))
        _init_arg_16500 = glam_release!(_init_arg_16500, glam_args)
        _init_arg_16501 = glam_release!(_init_arg_16501, glam_args)
        __active_16503_nnz_count_16512 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
        __active_16503_nnz_count_16512 = glam_release!(__active_16503_nnz_count_16512, glam_args)
        D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
        _changed_16498 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        __changed_16498_local_16610 = Finch.Scalar{false, Bool}(false)
        (_D_prev_16502, _active_16503, _changed_16498, D, G, ) = kernel_90382baef44e42c884e544f1aeeb7f3c(D, G, _D_prev_16499, _D_prev_16502, _active_16503, D_new, _changed_16498, __changed_16498_local_16610, finch_size(D, 0), finch_size(D, 1))
        __changed_16498_local_16610 = glam_release!(__changed_16498_local_16610, glam_args)
        _D_prev_16499 = glam_release!(_D_prev_16499, glam_args)
        D_new = glam_release!(D_new, glam_args)
        _init_arg_16509 = glam_size(_active_16503, 0)
        _init_arg_16510 = glam_size(_active_16503, 1)
        __active_16503_alt_16508 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_16509[]) * Int(_init_arg_16510[]))), Int(_init_arg_16510[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_16509[]) + 1)), zeros(Bool, Int(_init_arg_16509[]) * Int(_init_arg_16510[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_16509[])))
        _init_arg_16509 = glam_release!(_init_arg_16509, glam_args)
        _init_arg_16510 = glam_release!(_init_arg_16510, glam_args)
        __active_16503_in_dense_16511 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (__active_16503_alt_16508, __active_16503_in_dense_16511, _D_prev_16502, _active_16503, _changed_16498, D, G, ) = kernel_fd135c7b55d242ae8bf0e53aec863d78(__active_16503_alt_16508, _D_prev_16502, _active_16503, _changed_16498, D, G, __active_16503_in_dense_16511)
        while _changed_16498[]
            _changed_16498 = glam_release!(_changed_16498, glam_args)
            _D_prev_16499 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
            (__active_16503_alt_16508, _D_prev_16499, _D_prev_16502, _active_16503, D, G, ) = kernel_1e8412bb98b442e2b450261c67f8ab8f(D, __active_16503_alt_16508, _D_prev_16502, _active_16503, G, _D_prev_16499, finch_size(D, 0), finch_size(D, 1))
            __active_16503_in_dense_16511 = glam_release!(__active_16503_in_dense_16511, glam_args)
            __active_16503_size_16514 = glam_size(_active_16503, 0)
            __active_16503_size_16515 = glam_size(_active_16503, 1)
            _D_stored_16516 = glam_dimension_size(D, 0)
            _D_stored_16517 = glam_dimension_size(D, 1)
            __active_16503_est_16518 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            __active_16503_use_dense_16513 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__active_16503_alt_16508, __active_16503_use_dense_16513, _D_prev_16499, _D_prev_16502, _active_16503, D, G, ) = kernel_28ab2c7c242649d3b046cdb32737de21(_D_stored_16516, _D_stored_16517, __active_16503_size_16514, __active_16503_size_16515, __active_16503_alt_16508, _D_prev_16499, _D_prev_16502, _active_16503, D, G, __active_16503_est_16518, __active_16503_use_dense_16513)
            __active_16503_est_16518 = glam_release!(__active_16503_est_16518, glam_args)
            __active_16503_size_16514 = glam_release!(__active_16503_size_16514, glam_args)
            __active_16503_size_16515 = glam_release!(__active_16503_size_16515, glam_args)
            _D_stored_16516 = glam_release!(_D_stored_16516, glam_args)
            _D_stored_16517 = glam_release!(_D_stored_16517, glam_args)
            if __active_16503_use_dense_16513[]
                _active_16503 = glam_release!(_active_16503, glam_args)
                _active_16503 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_prev_16502, 0), finch_size(_D_prev_16502, 1), ))
                __active_16503_nnz_count_16512 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                ___active_16503_nnz_count_16512_local_16735 = Finch.Scalar{0, Int64}(0)
                (__active_16503_alt_16508, _D_prev_16499, _D_prev_16502, _active_16503, D, G, __active_16503_nnz_count_16512, ) = kernel_56516c3beba14a51a691f366e8df07af(_D_prev_16502, D, __active_16503_alt_16508, _D_prev_16499, G, _active_16503, __active_16503_nnz_count_16512, ___active_16503_nnz_count_16512_local_16735, finch_size(_D_prev_16502, 0), finch_size(_D_prev_16502, 1))
                ___active_16503_nnz_count_16512_local_16735 = glam_release!(___active_16503_nnz_count_16512_local_16735, glam_args)
                __active_16503_use_dense_16513 = glam_release!(__active_16503_use_dense_16513, glam_args)
                __active_16503_stored_16519 = glam_nnz(_active_16503, __active_16503_nnz_count_16512, 0)
                __active_16503_stored_16520 = glam_nnz(_active_16503, __active_16503_nnz_count_16512, 1)
                __active_16503_nnz_count_16512 = glam_release!(__active_16503_nnz_count_16512, glam_args)
                __active_16503_size_16521 = glam_size(_active_16503, 0)
                __active_16503_size_16522 = glam_size(_active_16503, 1)
                __active_16503_use_dense_16513 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                __active_16503_to_sparse_16523 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__active_16503_alt_16508, __active_16503_to_sparse_16523, __active_16503_use_dense_16513, _D_prev_16499, _D_prev_16502, _active_16503, D, G, ) = kernel_cffb7ac638e84f2e9370343b797f6887(__active_16503_stored_16519, __active_16503_stored_16520, __active_16503_size_16521, __active_16503_size_16522, __active_16503_alt_16508, _D_prev_16499, _D_prev_16502, _active_16503, D, G, __active_16503_use_dense_16513, __active_16503_to_sparse_16523)
                __active_16503_size_16521 = glam_release!(__active_16503_size_16521, glam_args)
                __active_16503_size_16522 = glam_release!(__active_16503_size_16522, glam_args)
                __active_16503_stored_16519 = glam_release!(__active_16503_stored_16519, glam_args)
                __active_16503_stored_16520 = glam_release!(__active_16503_stored_16520, glam_args)
                if __active_16503_to_sparse_16523[]
                    __active_16503_to_sparse_16523 = glam_release!(__active_16503_to_sparse_16523, glam_args)
                    __active_16503_alt_16508 = glam_release!(__active_16503_alt_16508, glam_args)
                    __active_16503_alt_16508 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_active_16503, 0), finch_size(_active_16503, 1), ))
                    (__active_16503_alt_16508, __active_16503_use_dense_16513, _D_prev_16499, _D_prev_16502, _active_16503, D, G, ) = kernel_b695b37601494e6b8eda88070fcd75a7(_active_16503, __active_16503_use_dense_16513, _D_prev_16499, _D_prev_16502, D, G, __active_16503_alt_16508, finch_size(_active_16503, 0), finch_size(_active_16503, 1))
                else
                    __active_16503_to_sparse_16523 = glam_release!(__active_16503_to_sparse_16523, glam_args)
                end
            else
                __active_16503_alt_16508 = glam_release!(__active_16503_alt_16508, glam_args)
                __active_16503_alt_16508 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_D_prev_16502, 0), finch_size(_D_prev_16502, 1), ))
                (__active_16503_alt_16508, __active_16503_use_dense_16513, _D_prev_16499, _D_prev_16502, _active_16503, D, G, ) = kernel_806102cc30e841c48c9696d53213c419(_D_prev_16502, D, __active_16503_use_dense_16513, _D_prev_16499, _active_16503, G, __active_16503_alt_16508, finch_size(_D_prev_16502, 0), finch_size(_D_prev_16502, 1))
            end
            __active_16503_in_dense_16511 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__active_16503_alt_16508, __active_16503_in_dense_16511, __active_16503_use_dense_16513, _D_prev_16499, _D_prev_16502, _active_16503, D, G, ) = kernel_973cfd97a0b54ae48ed25a0b86a9c29d(__active_16503_use_dense_16513, __active_16503_alt_16508, _D_prev_16499, _D_prev_16502, _active_16503, D, G, __active_16503_in_dense_16511)
            if __active_16503_use_dense_16513[]
                __active_16503_use_dense_16513 = glam_release!(__active_16503_use_dense_16513, glam_args)
                D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_active_16503, 0), finch_size(G, 1), ))
                (__active_16503_alt_16508, __active_16503_in_dense_16511, _D_prev_16499, _D_prev_16502, _active_16503, D, D_new, G, ) = kernel_5232834805fb49468310bc4cbe7f1f11(_active_16503, D, _D_prev_16502, G, __active_16503_alt_16508, __active_16503_in_dense_16511, _D_prev_16499, D_new, finch_size(_active_16503, 0), finch_size(_active_16503, 1), finch_size(G, 1))
            else
                __active_16503_use_dense_16513 = glam_release!(__active_16503_use_dense_16513, glam_args)
                D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_16503_alt_16508, 0), finch_size(G, 1), ))
                (__active_16503_alt_16508, __active_16503_in_dense_16511, _D_prev_16499, _D_prev_16502, _active_16503, D, D_new, G, ) = kernel_d1061203976f486a99830f97e79be6a2(__active_16503_alt_16508, D, _D_prev_16502, G, __active_16503_in_dense_16511, _D_prev_16499, _active_16503, D_new, finch_size(__active_16503_alt_16508, 0), finch_size(__active_16503_alt_16508, 1), finch_size(G, 1))
            end
            _changed_16498 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            __changed_16498_local_16964 = Finch.Scalar{false, Bool}(false)
            (__active_16503_alt_16508, __active_16503_in_dense_16511, _D_prev_16502, _active_16503, _changed_16498, D, G, ) = kernel_74e1b19f51844319a327cd171cf5b27e(D, D_new, _D_prev_16499, __active_16503_alt_16508, __active_16503_in_dense_16511, _D_prev_16502, _active_16503, G, _changed_16498, __changed_16498_local_16964, finch_size(D, 0), finch_size(D, 1))
            __changed_16498_local_16964 = glam_release!(__changed_16498_local_16964, glam_args)
            _D_prev_16499 = glam_release!(_D_prev_16499, glam_args)
            D_new = glam_release!(D_new, glam_args)
        end
        _changed_16498 = glam_release!(_changed_16498, glam_args)
        __active_16503_in_alt_16524 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (__active_16503_in_alt_16524, D, ) = kernel_5f06a93b99f54e2f8547d62d3e2fbb52(__active_16503_in_dense_16511, D, __active_16503_in_alt_16524)
        __active_16503_alt_16508 = glam_release!(__active_16503_alt_16508, glam_args)
        __active_16503_in_dense_16511 = glam_release!(__active_16503_in_dense_16511, glam_args)
        _D_prev_16502 = glam_release!(_D_prev_16502, glam_args)
        _active_16503 = glam_release!(_active_16503, glam_args)
        if __active_16503_in_alt_16524[]
            __active_16503_in_alt_16524 = glam_release!(__active_16503_in_alt_16524, glam_args)
        else
            __active_16503_in_alt_16524 = glam_release!(__active_16503_in_alt_16524, glam_args)
        end
        break
    end
    _changed_16498 = glam_release!(_changed_16498, glam_args)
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
