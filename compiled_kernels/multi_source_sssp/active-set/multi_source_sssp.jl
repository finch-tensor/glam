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
    Finch.@finch_kernel function kernel_f021b0162532477783a3f3832b4a2778(v0,v1,v2,v3,v4)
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
# arguments: #init_arg#3723 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#3724 :: FiberTensorFType(ElementLevelFType(fv=0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#3721 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #changed#3721, #init_arg#3723, #init_arg#3724, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_63af539e6486457aa391a01d5a48311c(v0,v1,v2,v3,v4)
        v4[] := true
        return v4,v0,v1,v2,v3
    end
end)

# block kernel 2
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #init_arg#3723 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#3724 :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#3725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: #D_prev#3725, #init_arg#3723, #init_arg#3724, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = 1
        v6 = 1
    Finch.@finch_kernel function kernel_f73acc5603f44c75b75892267475fa24(v0,v1,v2,v3,v4,v5,v6)
        v4 .= Inf
        for v11 = 1:v5
            for v12 = 1:v6
                v4[v12,v11] <<Finch.initwrite(Inf)>>= v0[v12,v11]
            end
        end
        return v4,v1,v2,v0,v3
    end
end)

# block kernel 3
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#3725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#3726 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #changed#3721 :: FiberTensorFType(ElementLevelFType(fv=False)), ##changed#3721_local#3823 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: #D_prev#3725, #active#3726, #changed#3721, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = 1
        v8 = 1
    Finch.@finch_kernel function kernel_ca8fb43bc28a4674b48d7cb315cbedc8(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v4 .= Inf
        for v17 = 1:v7
            for v18 = 1:v8
                let v19 = v0[v18,v17]
                    if !isequal(v19,Inf)
                        for v20 = 1:v8
                            v4[v20,v17] <<min>>= (v19 + v1[v20,v18])
                        end
                    end
                end
            end
        end
        for v21 = 1:v7
            for v22 = 1:v8
                v0[v22,v21] <<min>>= v4[v22,v21]
            end
        end
        v6 .= false
        for v23 = 1:v7
            for v24 = 1:v8
                v6[] |= !isequal(v0[v24,v23],v2[v24,v23])
            end
        end
        v5 .= false
        v5[] := v6[]
        return v2,v3,v5,v0,v1
    end
end)

# block kernel 4
# arguments: ##active#3726_alt#3731 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#3725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#3726 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #changed#3721 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#3726_in_dense#3734 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#3726_alt#3731, ##active#3726_in_dense#3734, #D_prev#3725, #active#3726, #changed#3721, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_400f6693c1f7421d998d99ce31b364a2(v0,v1,v2,v3,v4,v5,v6)
        v6[] := true
        return v0,v6,v1,v2,v3,v4,v5
    end
end)

# block kernel 5
# arguments: #D_stored#3739 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_stored#3740 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#3726_size#3737 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#3726_size#3738 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#3726_alt#3731 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#3725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#3726 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#3726_est#3741 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#3726_use_dense#3736 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#3726_alt#3731, ##active#3726_use_dense#3736, #D_prev#3725, #active#3726, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_1547a077916b45d2b9cfc3af1a05988b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v9[] := min((v0[] * v1[]),(v2[] * v3[]))
        v10[] := (v9[] > (0.04 * (v2[] * v3[])))
        return v4,v10,v5,v6,v7,v8
    end
end)

# block kernel 6
# arguments: #D_prev#3725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#3726_alt#3731 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#3726 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#3726_nnz_count#3735 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#3726_nnz_count#3735_local#3914 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##active#3726_alt#3731, #active#3726, D, G, ##active#3726_nnz_count#3735
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Scalar{0, Int64}(0)
        v7 = 1
        v8 = 1
    Finch.@finch_kernel function kernel_6da89a8210144589b7521b9551304982(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v4 .= Inf
        v6 .= 0
        for v17 = 1:v7
            for v18 = 1:v8
                let v19 = v1[v18,v17]
                    let v20 = v0[v18,v17]
                        v4[v18,v17] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v20,v19),v19,Inf)
                        v6[] += !isequal(ifelse(!isequal(v20,v19),v19,Inf),Inf)
                    end
                end
            end
        end
        v5 .= 0
        v5[] := v6[]
        return v2,v4,v1,v3,v5
    end
end)

# block kernel 7
# arguments: ##active#3726_stored#3742 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#3726_stored#3743 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#3726_size#3744 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#3726_size#3745 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#3726_alt#3731 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #active#3726 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#3726_use_dense#3736 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#3726_to_sparse#3746 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#3726_alt#3731, ##active#3726_to_sparse#3746, ##active#3726_use_dense#3736, #active#3726, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_387dc08176864eef978c070c794ac025(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v8[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v9 .= false
        v9[] <<Finch.initwrite(false)>>= !(v8[])
        return v4,v9,v8,v5,v6,v7
    end
end)

# block kernel 8
# arguments: #active#3726 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#3726_use_dense#3736 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#3726_alt#3731 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#3726_alt#3731, ##active#3726_use_dense#3736, #active#3726, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = 1
        v6 = 1
    Finch.@finch_kernel function kernel_eb55c3b8067d498da17502dd0faffbd1(v0,v1,v2,v3,v4,v5,v6)
        v4 .= Inf
        for v13 = 1:v5
            for v14 = 1:v6
                let v15 = v0[v14,v13]
                    if !isequal(v15,Inf)
                        v4[v14,v13] <<Finch.initwrite(Inf)>>= v15
                    end
                end
            end
        end
        return v4,v1,v0,v2,v3
    end
end)

# block kernel 9
# arguments: #D_prev#3725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#3726_use_dense#3736 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#3726 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#3726_alt#3731 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#3726_alt#3731, ##active#3726_use_dense#3736, #active#3726, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = 1
        v7 = 1
    Finch.@finch_kernel function kernel_296a560abe594257aa88d611b7b6ac59(v0,v1,v2,v3,v4,v5,v6,v7)
        v5 .= Inf
        for v16 = 1:v6
            for v17 = 1:v7
                let v18 = v1[v17,v16]
                    let v19 = v0[v17,v16]
                        if !isequal(ifelse(!isequal(v19,v18),v18,Inf),Inf)
                            v5[v17,v16] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v19,v18),v18,Inf)
                        end
                    end
                end
            end
        end
        return v5,v2,v3,v1,v4
    end
end)

# block kernel 10
# arguments: ##active#3726_use_dense#3736 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#3726_alt#3731 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #active#3726 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#3726_in_dense#3734 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#3725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#3726_alt#3731, ##active#3726_in_dense#3734, ##active#3726_use_dense#3736, #D_prev#3725, #active#3726, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = 1
        v8 = 1
    Finch.@finch_kernel function kernel_17fe440a95b04aa88eb4fdcb34181e6d(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v5 .= false
        v5[] <<Finch.initwrite(false)>>= v0[]
        v6 .= Inf
        for v17 = 1:v7
            for v18 = 1:v8
                v6[v18,v17] <<Finch.initwrite(Inf)>>= v1[v18,v17]
            end
        end
        return v2,v5,v0,v6,v3,v1,v4
    end
end)

# block kernel 11
# arguments: #active#3726 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#3726_alt#3731 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#3726_in_dense#3734 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#3725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#3726_alt#3731, ##active#3726_in_dense#3734, #D_prev#3725, #active#3726, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = 1
        v8 = 1
        v10 = 1
    Finch.@finch_kernel function kernel_a77cedc447704077b6534892413bec3d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v10)
        v6 .= Inf
        for v19 = 1:v7
            for v20 = 1:v8
                let v21 = v0[v20,v19]
                    if !isequal(v21,Inf)
                        for v22 = 1:v10
                            v6[v22,v19] <<min>>= (v21 + v1[v22,v20])
                        end
                    end
                end
            end
        end
        return v2,v3,v4,v0,v5,v6,v1
    end
end)

# block kernel 12
# arguments: ##active#3726_alt#3731 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#3726_in_dense#3734 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#3725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#3726 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#3726_alt#3731, ##active#3726_in_dense#3734, #D_prev#3725, #active#3726, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = 1
        v8 = 1
        v10 = 1
    Finch.@finch_kernel function kernel_3a7a7dde098a425cbab223872935fa57(v0,v1,v2,v3,v4,v5,v6,v7,v8,v10)
        v6 .= Inf
        for v19 = 1:v7
            for v20 = 1:v8
                let v21 = v0[v20,v19]
                    if !isequal(v21,Inf)
                        for v22 = 1:v10
                            v6[v22,v19] <<min>>= (v21 + v1[v22,v20])
                        end
                    end
                end
            end
        end
        return v0,v2,v3,v4,v5,v6,v1
    end
end)

# block kernel 13
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#3725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#3726_alt#3731 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#3726_in_dense#3734 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#3726 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#3721 :: FiberTensorFType(ElementLevelFType(fv=False)), ##changed#3721_local#4105 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##active#3726_alt#3731, ##active#3726_in_dense#3734, #D_prev#3725, #active#3726, #changed#3721, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Scalar{false, Bool}(false)
        v9 = 1
        v10 = 1
    Finch.@finch_kernel function kernel_22268048134f46bc94c8869d5a758611(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        for v21 = 1:v9
            for v22 = 1:v10
                v0[v22,v21] <<min>>= v1[v22,v21]
            end
        end
        v8 .= false
        for v23 = 1:v9
            for v24 = 1:v10
                v8[] |= !isequal(v0[v24,v23],v2[v24,v23])
            end
        end
        v7 .= false
        v7[] := v8[]
        return v3,v4,v2,v5,v7,v0,v6
    end
end)

# block kernel 14
# arguments: ##active#3726_in_dense#3734 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#3726_in_alt#3747 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#3726_in_alt#3747, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_068215aa1d274aa6a1a4ee9dc177b7af(v0,v1,v2)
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
    local D, _init_arg_3723, _init_arg_3724, _changed_3721, _D_prev_3725, _active_3726, __active_3726_nnz_count_3735, D_new, __changed_3721_local_3823, _init_arg_3732, _init_arg_3733, __active_3726_alt_3731, __active_3726_in_dense_3734, __active_3726_size_3737, __active_3726_size_3738, _D_stored_3739, _D_stored_3740, __active_3726_est_3741, __active_3726_use_dense_3736, ___active_3726_nnz_count_3735_local_3914, __active_3726_stored_3742, __active_3726_stored_3743, __active_3726_size_3744, __active_3726_size_3745, __active_3726_to_sparse_3746, __changed_3721_local_4105, __active_3726_in_alt_3747
    glam_args = (G, S, )
    D = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(S, 0), finch_size(S, 1), ))
    (D, G, ) = kernel_f021b0162532477783a3f3832b4a2778(S, G, D, finch_size(S, 0), finch_size(S, 1))
    _init_arg_3723 = glam_size(D, 0)
    _init_arg_3724 = glam_size(D, 1)
    _changed_3721 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    (_changed_3721, _init_arg_3723, _init_arg_3724, D, G, ) = kernel_63af539e6486457aa391a01d5a48311c(_init_arg_3723, _init_arg_3724, D, G, _changed_3721)
    while _changed_3721[]
        _changed_3721 = glam_release!(_changed_3721, glam_args)
        _D_prev_3725 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
        (_D_prev_3725, _init_arg_3723, _init_arg_3724, D, G, ) = kernel_f73acc5603f44c75b75892267475fa24(D, _init_arg_3723, _init_arg_3724, G, _D_prev_3725, finch_size(D, 0), finch_size(D, 1))
        _active_3726 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_3723[]) * Int(_init_arg_3724[]))), Int(_init_arg_3724[])), Int(_init_arg_3723[])))
        _init_arg_3723 = glam_release!(_init_arg_3723, glam_args)
        _init_arg_3724 = glam_release!(_init_arg_3724, glam_args)
        __active_3726_nnz_count_3735 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
        __active_3726_nnz_count_3735 = glam_release!(__active_3726_nnz_count_3735, glam_args)
        D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
        _changed_3721 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        __changed_3721_local_3823 = Finch.Scalar{false, Bool}(false)
        (_D_prev_3725, _active_3726, _changed_3721, D, G, ) = kernel_ca8fb43bc28a4674b48d7cb315cbedc8(D, G, _D_prev_3725, _active_3726, D_new, _changed_3721, __changed_3721_local_3823, finch_size(D, 0), finch_size(D, 1))
        __changed_3721_local_3823 = glam_release!(__changed_3721_local_3823, glam_args)
        D_new = glam_release!(D_new, glam_args)
        _init_arg_3732 = glam_size(_active_3726, 0)
        _init_arg_3733 = glam_size(_active_3726, 1)
        __active_3726_alt_3731 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_3732[]) * Int(_init_arg_3733[]))), Int(_init_arg_3733[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_3732[]) + 1)), zeros(Bool, Int(_init_arg_3732[]) * Int(_init_arg_3733[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_3732[])))
        _init_arg_3732 = glam_release!(_init_arg_3732, glam_args)
        _init_arg_3733 = glam_release!(_init_arg_3733, glam_args)
        __active_3726_in_dense_3734 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (__active_3726_alt_3731, __active_3726_in_dense_3734, _D_prev_3725, _active_3726, _changed_3721, D, G, ) = kernel_400f6693c1f7421d998d99ce31b364a2(__active_3726_alt_3731, _D_prev_3725, _active_3726, _changed_3721, D, G, __active_3726_in_dense_3734)
        while _changed_3721[]
            _changed_3721 = glam_release!(_changed_3721, glam_args)
            __active_3726_size_3737 = glam_size(_active_3726, 0)
            __active_3726_in_dense_3734 = glam_release!(__active_3726_in_dense_3734, glam_args)
            __active_3726_size_3738 = glam_size(_active_3726, 1)
            _D_stored_3739 = glam_dimension_size(D, 0)
            _D_stored_3740 = glam_dimension_size(D, 1)
            __active_3726_est_3741 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            __active_3726_use_dense_3736 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__active_3726_alt_3731, __active_3726_use_dense_3736, _D_prev_3725, _active_3726, D, G, ) = kernel_1547a077916b45d2b9cfc3af1a05988b(_D_stored_3739, _D_stored_3740, __active_3726_size_3737, __active_3726_size_3738, __active_3726_alt_3731, _D_prev_3725, _active_3726, D, G, __active_3726_est_3741, __active_3726_use_dense_3736)
            __active_3726_est_3741 = glam_release!(__active_3726_est_3741, glam_args)
            __active_3726_size_3737 = glam_release!(__active_3726_size_3737, glam_args)
            __active_3726_size_3738 = glam_release!(__active_3726_size_3738, glam_args)
            _D_stored_3739 = glam_release!(_D_stored_3739, glam_args)
            _D_stored_3740 = glam_release!(_D_stored_3740, glam_args)
            if __active_3726_use_dense_3736[]
                _active_3726 = glam_release!(_active_3726, glam_args)
                _active_3726 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_prev_3725, 0), finch_size(_D_prev_3725, 1), ))
                __active_3726_nnz_count_3735 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                ___active_3726_nnz_count_3735_local_3914 = Finch.Scalar{0, Int64}(0)
                (__active_3726_alt_3731, _active_3726, D, G, __active_3726_nnz_count_3735, ) = kernel_6da89a8210144589b7521b9551304982(_D_prev_3725, D, __active_3726_alt_3731, G, _active_3726, __active_3726_nnz_count_3735, ___active_3726_nnz_count_3735_local_3914, finch_size(_D_prev_3725, 0), finch_size(_D_prev_3725, 1))
                ___active_3726_nnz_count_3735_local_3914 = glam_release!(___active_3726_nnz_count_3735_local_3914, glam_args)
                __active_3726_use_dense_3736 = glam_release!(__active_3726_use_dense_3736, glam_args)
                _D_prev_3725 = glam_release!(_D_prev_3725, glam_args)
                __active_3726_stored_3742 = glam_nnz(_active_3726, __active_3726_nnz_count_3735, 0)
                __active_3726_stored_3743 = glam_nnz(_active_3726, __active_3726_nnz_count_3735, 1)
                __active_3726_nnz_count_3735 = glam_release!(__active_3726_nnz_count_3735, glam_args)
                __active_3726_size_3744 = glam_size(_active_3726, 0)
                __active_3726_size_3745 = glam_size(_active_3726, 1)
                __active_3726_use_dense_3736 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                __active_3726_to_sparse_3746 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__active_3726_alt_3731, __active_3726_to_sparse_3746, __active_3726_use_dense_3736, _active_3726, D, G, ) = kernel_387dc08176864eef978c070c794ac025(__active_3726_stored_3742, __active_3726_stored_3743, __active_3726_size_3744, __active_3726_size_3745, __active_3726_alt_3731, _active_3726, D, G, __active_3726_use_dense_3736, __active_3726_to_sparse_3746)
                __active_3726_size_3744 = glam_release!(__active_3726_size_3744, glam_args)
                __active_3726_size_3745 = glam_release!(__active_3726_size_3745, glam_args)
                __active_3726_stored_3742 = glam_release!(__active_3726_stored_3742, glam_args)
                __active_3726_stored_3743 = glam_release!(__active_3726_stored_3743, glam_args)
                if __active_3726_to_sparse_3746[]
                    __active_3726_to_sparse_3746 = glam_release!(__active_3726_to_sparse_3746, glam_args)
                    __active_3726_alt_3731 = glam_release!(__active_3726_alt_3731, glam_args)
                    __active_3726_alt_3731 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_active_3726, 0), finch_size(_active_3726, 1), ))
                    (__active_3726_alt_3731, __active_3726_use_dense_3736, _active_3726, D, G, ) = kernel_eb55c3b8067d498da17502dd0faffbd1(_active_3726, __active_3726_use_dense_3736, D, G, __active_3726_alt_3731, finch_size(_active_3726, 0), finch_size(_active_3726, 1))
                else
                    __active_3726_to_sparse_3746 = glam_release!(__active_3726_to_sparse_3746, glam_args)
                end
            else
                __active_3726_alt_3731 = glam_release!(__active_3726_alt_3731, glam_args)
                __active_3726_alt_3731 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_D_prev_3725, 0), finch_size(_D_prev_3725, 1), ))
                (__active_3726_alt_3731, __active_3726_use_dense_3736, _active_3726, D, G, ) = kernel_296a560abe594257aa88d611b7b6ac59(_D_prev_3725, D, __active_3726_use_dense_3736, _active_3726, G, __active_3726_alt_3731, finch_size(_D_prev_3725, 0), finch_size(_D_prev_3725, 1))
                _D_prev_3725 = glam_release!(_D_prev_3725, glam_args)
            end
            __active_3726_in_dense_3734 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            _D_prev_3725 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
            (__active_3726_alt_3731, __active_3726_in_dense_3734, __active_3726_use_dense_3736, _D_prev_3725, _active_3726, D, G, ) = kernel_17fe440a95b04aa88eb4fdcb34181e6d(__active_3726_use_dense_3736, D, __active_3726_alt_3731, _active_3726, G, __active_3726_in_dense_3734, _D_prev_3725, finch_size(D, 0), finch_size(D, 1))
            if __active_3726_use_dense_3736[]
                __active_3726_use_dense_3736 = glam_release!(__active_3726_use_dense_3736, glam_args)
                D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_active_3726, 0), finch_size(G, 1), ))
                (__active_3726_alt_3731, __active_3726_in_dense_3734, _D_prev_3725, _active_3726, D, D_new, G, ) = kernel_a77cedc447704077b6534892413bec3d(_active_3726, G, __active_3726_alt_3731, __active_3726_in_dense_3734, _D_prev_3725, D, D_new, finch_size(_active_3726, 0), finch_size(_active_3726, 1), finch_size(G, 1))
            else
                __active_3726_use_dense_3736 = glam_release!(__active_3726_use_dense_3736, glam_args)
                D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_3726_alt_3731, 0), finch_size(G, 1), ))
                (__active_3726_alt_3731, __active_3726_in_dense_3734, _D_prev_3725, _active_3726, D, D_new, G, ) = kernel_3a7a7dde098a425cbab223872935fa57(__active_3726_alt_3731, G, __active_3726_in_dense_3734, _D_prev_3725, _active_3726, D, D_new, finch_size(__active_3726_alt_3731, 0), finch_size(__active_3726_alt_3731, 1), finch_size(G, 1))
            end
            _changed_3721 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            __changed_3721_local_4105 = Finch.Scalar{false, Bool}(false)
            (__active_3726_alt_3731, __active_3726_in_dense_3734, _D_prev_3725, _active_3726, _changed_3721, D, G, ) = kernel_22268048134f46bc94c8869d5a758611(D, D_new, _D_prev_3725, __active_3726_alt_3731, __active_3726_in_dense_3734, _active_3726, G, _changed_3721, __changed_3721_local_4105, finch_size(D, 0), finch_size(D, 1))
            __changed_3721_local_4105 = glam_release!(__changed_3721_local_4105, glam_args)
            D_new = glam_release!(D_new, glam_args)
        end
        _changed_3721 = glam_release!(_changed_3721, glam_args)
        __active_3726_in_alt_3747 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (__active_3726_in_alt_3747, D, ) = kernel_068215aa1d274aa6a1a4ee9dc177b7af(__active_3726_in_dense_3734, D, __active_3726_in_alt_3747)
        __active_3726_alt_3731 = glam_release!(__active_3726_alt_3731, glam_args)
        __active_3726_in_dense_3734 = glam_release!(__active_3726_in_dense_3734, glam_args)
        _D_prev_3725 = glam_release!(_D_prev_3725, glam_args)
        _active_3726 = glam_release!(_active_3726, glam_args)
        if __active_3726_in_alt_3747[]
            __active_3726_in_alt_3747 = glam_release!(__active_3726_in_alt_3747, glam_args)
        else
            __active_3726_in_alt_3747 = glam_release!(__active_3726_in_alt_3747, glam_args)
        end
        break
    end
    _changed_3721 = glam_release!(_changed_3721, glam_args)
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
