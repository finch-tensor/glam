module Glam_sssp

using Finch

const GLAM_ARG_NAMES = ("G", "source", )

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
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), source :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
    Finch.@finch_kernel function kernel_bbdafe113e3f4e44bc57ef98c452455e(v0,v1,v2)
        v0 .= Inf
        v0[identity(v1[] + 1)] <<Finch.initwrite(Inf)>>= 0.0
        return v0,v2
    end
end)

# block kernel 1
# arguments: #init_arg#12659 :: FiberTensorFType(ElementLevelFType(fv=0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#12657 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #changed#12657, #init_arg#12659, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_61a1025b390046deb762c3ec72cfbc91(v0,v1,v2,v3)
        v3[] := true
        return v3,v0,v1,v2
    end
end)

# block kernel 2
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #init_arg#12659 :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#12658 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#12660 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: #D_prev#12658, #D_prev#12660, #init_arg#12659, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = 1
    Finch.@finch_kernel function kernel_c266aeaca2c84c5aa390edcb9841258a(v0,v1,v2,v3,v4,v5)
        v3 .= Inf
        v4 .= Inf
        for v10 = 1:v5
            let v11 = v0[v10]
                v3[v10] <<Finch.initwrite(Inf)>>= v11
                v4[v10] <<Finch.initwrite(Inf)>>= v11
            end
        end
        return v3,v4,v1,v0,v2
    end
end)

# block kernel 3
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#12658 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#12660 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#12661 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #changed#12657 :: FiberTensorFType(ElementLevelFType(fv=False)), ##changed#12657_local#12738 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: #D_prev#12660, #active#12661, #changed#12657, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Scalar{false, Bool}(false)
        v8 = 1
    Finch.@finch_kernel function kernel_969dc51d97b9418ab47bc8b6d111de0f(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v5 .= Inf
        for v15 = 1:v8
            let v16 = v0[v15]
                if !isequal(v16,Inf)
                    for v17 = 1:v8
                        v5[v17] <<min>>= (v16 + v1[v17,v15])
                    end
                end
            end
        end
        for v18 = 1:v8
            v0[v18] <<min>>= v5[v18]
        end
        v7 .= false
        for v19 = 1:v8
            v7[] |= !isequal(v0[v19],v2[v19])
        end
        v6 .= false
        v6[] := v7[]
        return v3,v4,v6,v0,v1
    end
end)

# block kernel 4
# arguments: ##active#12661_alt#12664 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#12660 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#12661 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #changed#12657 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#12661_in_dense#12666 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#12661_alt#12664, ##active#12661_in_dense#12666, #D_prev#12660, #active#12661, #changed#12657, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_32cc982197434e959df70db927f689d6(v0,v1,v2,v3,v4,v5,v6)
        v6[] := true
        return v0,v6,v1,v2,v3,v4,v5
    end
end)

# block kernel 5
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#12661_alt#12664 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#12660 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#12661 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#12658 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##active#12661_alt#12664, #D_prev#12658, #D_prev#12660, #active#12661, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = 1
    Finch.@finch_kernel function kernel_73b6c95b5cc54b4d8ee7d22da7735d1a(v0,v1,v2,v3,v4,v5,v6)
        v5 .= Inf
        for v13 = 1:v6
            v5[v13] <<Finch.initwrite(Inf)>>= v0[v13]
        end
        return v1,v5,v2,v3,v0,v4
    end
end)

# block kernel 6
# arguments: #D_stored#12670 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#12661_size#12669 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#12661_alt#12664 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#12658 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#12660 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#12661 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#12661_est#12671 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#12661_use_dense#12668 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#12661_alt#12664, ##active#12661_use_dense#12668, #D_prev#12658, #D_prev#12660, #active#12661, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_a69b7253277a47c7a7191e27b06cf2e2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v8[] := min(v0[],v1[])
        v9[] := (v8[] > (0.04 * v1[]))
        return v2,v9,v3,v4,v5,v6,v7
    end
end)

# block kernel 7
# arguments: #D_prev#12660 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#12661_alt#12664 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#12658 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#12661 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#12661_nnz_count#12667 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#12661_nnz_count#12667_local#12837 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##active#12661_alt#12664, #D_prev#12658, #D_prev#12660, #active#12661, D, G, ##active#12661_nnz_count#12667
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = 1
    Finch.@finch_kernel function kernel_f3b34c4e3e0b4ddfaa301ca8653ec9e5(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v5 .= Inf
        v7 .= 0
        for v15 = 1:v8
            let v16 = v1[v15]
                let v17 = v0[v15]
                    v5[v15] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v17,v16),v16,Inf)
                    v7[] += !isequal(ifelse(!isequal(v17,v16),v16,Inf),Inf)
                end
            end
        end
        v6 .= 0
        v6[] := v7[]
        return v2,v3,v0,v5,v1,v4,v6
    end
end)

# block kernel 8
# arguments: ##active#12661_stored#12672 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#12661_size#12673 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#12661_alt#12664 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#12658 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#12660 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#12661 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#12661_use_dense#12668 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#12661_to_sparse#12674 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#12661_alt#12664, ##active#12661_to_sparse#12674, ##active#12661_use_dense#12668, #D_prev#12658, #D_prev#12660, #active#12661, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_a233185b32f54fc1abd80903fe952785(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v8[] := (v0[] > (0.04 * v1[]))
        v9 .= false
        v9[] <<Finch.initwrite(false)>>= !(v8[])
        return v2,v9,v8,v3,v4,v5,v6,v7
    end
end)

# block kernel 9
# arguments: #active#12661 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#12661_use_dense#12668 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#12658 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#12660 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#12661_alt#12664 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##active#12661_alt#12664, ##active#12661_use_dense#12668, #D_prev#12658, #D_prev#12660, #active#12661, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = 1
    Finch.@finch_kernel function kernel_0e8968a176334543bcf7eda3a17104f1(v0,v1,v2,v3,v4,v5,v6,v7)
        v6 .= Inf
        for v14 = 1:v7
            let v15 = v0[v14]
                if !isequal(v15,Inf)
                    v6[v14] <<Finch.initwrite(Inf)>>= v15
                end
            end
        end
        return v6,v1,v2,v3,v0,v4,v5
    end
end)

# block kernel 10
# arguments: #D_prev#12660 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#12661_use_dense#12668 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#12658 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#12661 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#12661_alt#12664 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##active#12661_alt#12664, ##active#12661_use_dense#12668, #D_prev#12658, #D_prev#12660, #active#12661, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = 1
    Finch.@finch_kernel function kernel_14879463c7c7418388c99f2de10aab99(v0,v1,v2,v3,v4,v5,v6,v7)
        v6 .= Inf
        for v14 = 1:v7
            let v15 = v1[v14]
                let v16 = v0[v14]
                    if !isequal(ifelse(!isequal(v16,v15),v15,Inf),Inf)
                        v6[v14] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v16,v15),v15,Inf)
                    end
                end
            end
        end
        return v6,v2,v3,v0,v4,v1,v5
    end
end)

# block kernel 11
# arguments: ##active#12661_use_dense#12668 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#12661_alt#12664 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#12658 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#12660 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#12661 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#12661_in_dense#12666 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#12661_alt#12664, ##active#12661_in_dense#12666, ##active#12661_use_dense#12668, #D_prev#12658, #D_prev#12660, #active#12661, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_4cf04d36f38a40f3aebf20b7e0b61bb9(v0,v1,v2,v3,v4,v5,v6,v7)
        v7 .= false
        v7[] <<Finch.initwrite(false)>>= v0[]
        return v1,v7,v0,v2,v3,v4,v5,v6
    end
end)

# block kernel 12
# arguments: #active#12661 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#12660 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#12661_alt#12664 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#12661_in_dense#12666 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#12658 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##active#12661_alt#12664, ##active#12661_in_dense#12666, #D_prev#12658, #D_prev#12660, #active#12661, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_86e0961537dc41baa913ce389eb82a04(v0,v1,v2,v3,v4,v5,v6,v7,v8,v12)
        v7 .= Inf
        for v16 = 1:v8
            let v17 = v0[v16]
                if !isequal(v17,Inf)
                    v2[v16] := v1[v16]
                end
                if !isequal(v17,Inf)
                    for v18 = 1:v12
                        v7[v18] <<min>>= (v17 + v3[v18,v16])
                    end
                end
            end
        end
        return v4,v5,v6,v2,v0,v1,v7,v3
    end
end)

# block kernel 13
# arguments: ##active#12661_alt#12664 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#12660 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#12661_in_dense#12666 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#12658 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#12661 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##active#12661_alt#12664, ##active#12661_in_dense#12666, #D_prev#12658, #D_prev#12660, #active#12661, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_62157cc3d6e24ac7b066a70b2beffc89(v0,v1,v2,v3,v4,v5,v6,v7,v8,v12)
        v7 .= Inf
        for v16 = 1:v8
            let v17 = v0[v16]
                if !isequal(v17,Inf)
                    v2[v16] := v1[v16]
                end
                if !isequal(v17,Inf)
                    for v18 = 1:v12
                        v7[v18] <<min>>= (v17 + v3[v18,v16])
                    end
                end
            end
        end
        return v0,v4,v5,v2,v6,v1,v7,v3
    end
end)

# block kernel 14
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#12658 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#12661_alt#12664 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#12661_in_dense#12666 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#12660 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#12661 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#12657 :: FiberTensorFType(ElementLevelFType(fv=False)), ##changed#12657_local#13016 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##active#12661_alt#12664, ##active#12661_in_dense#12666, #D_prev#12660, #active#12661, #changed#12657, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Scalar{false, Bool}(false)
        v10 = 1
    Finch.@finch_kernel function kernel_f54b25e523cf4506bbd9b21ff501da36(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        for v18 = 1:v10
            v0[v18] <<min>>= v1[v18]
        end
        v9 .= false
        for v19 = 1:v10
            v9[] |= !isequal(v0[v19],v2[v19])
        end
        v8 .= false
        v8[] := v9[]
        return v3,v4,v5,v6,v8,v0,v7
    end
end)

# block kernel 15
# arguments: ##active#12661_in_dense#12666 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#12661_in_alt#12675 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#12661_in_alt#12675, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_82c1b4172d7f4ffab4670038b6b0e2fe(v0,v1,v2)
        v2 .= false
        v2[] <<Finch.initwrite(false)>>= !(v0[])
        return v2,v1
    end
end)

glam_alloc_1() = Finch.Tensor(Finch.ElementLevel(false, Vector{Bool}(undef, 1)))
const GLAM_POOL_1 = glam_pool(typeof(glam_alloc_1()))
glam_alloc_2(d1) = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Vector{Float64}(undef, d1)), d1))
const GLAM_POOL_2 = glam_pool(typeof(glam_alloc_2(1)))
glam_alloc_3() = Finch.Tensor(Finch.ElementLevel(0.0, Vector{Float64}(undef, 1)))
const GLAM_POOL_3 = glam_pool(typeof(glam_alloc_3()))
glam_alloc_4() = Finch.Tensor(Finch.ElementLevel(0, Vector{Int64}(undef, 1)))
const GLAM_POOL_4 = glam_pool(typeof(glam_alloc_4()))
glam_alloc_5(d1) = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), d1)), d1, Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, d1), Finch.PlusOneVector(Int64[])))
const GLAM_POOL_5 = glam_pool(typeof(glam_alloc_5(1)))

function sssp(G, source)
    local nG0, D, _init_arg_12659, _changed_12657, _D_prev_12658, _D_prev_12660, _active_12661, __active_12661_nnz_count_12667, D_new, __changed_12657_local_12738, _init_arg_12665, __active_12661_alt_12664, __active_12661_in_dense_12666, __active_12661_size_12669, _D_stored_12670, __active_12661_est_12671, __active_12661_use_dense_12668, ___active_12661_nnz_count_12667_local_12837, __active_12661_stored_12672, __active_12661_size_12673, __active_12661_to_sparse_12674, __changed_12657_local_13016, __active_12661_in_alt_12675
    glam_args = (G, source, )
    nG0 = glam_size(G, 0)
    D = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(nG0[]))), Int(nG0[])))
    nG0 = glam_release!(nG0, glam_args)
    (D, G, ) = kernel_bbdafe113e3f4e44bc57ef98c452455e(D, source, G)
    _init_arg_12659 = glam_size(D, 0)
    _changed_12657 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_changed_12657, _init_arg_12659, D, G, ) = kernel_61a1025b390046deb762c3ec72cfbc91(_init_arg_12659, D, G, _changed_12657)
    while _changed_12657[]
        _changed_12657 = glam_release!(_changed_12657, glam_args)
        _D_prev_12658 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(D, 0), ))
        _D_prev_12660 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(D, 0), ))
        (_D_prev_12658, _D_prev_12660, _init_arg_12659, D, G, ) = kernel_c266aeaca2c84c5aa390edcb9841258a(D, _init_arg_12659, G, _D_prev_12658, _D_prev_12660, finch_size(D, 0))
        _active_12661 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_12659[]))), Int(_init_arg_12659[])))
        _init_arg_12659 = glam_release!(_init_arg_12659, glam_args)
        __active_12661_nnz_count_12667 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
        __active_12661_nnz_count_12667 = glam_release!(__active_12661_nnz_count_12667, glam_args)
        D_new = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(D, 0), ))
        _changed_12657 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        __changed_12657_local_12738 = Finch.Scalar{false, Bool}(false)
        (_D_prev_12660, _active_12661, _changed_12657, D, G, ) = kernel_969dc51d97b9418ab47bc8b6d111de0f(D, G, _D_prev_12658, _D_prev_12660, _active_12661, D_new, _changed_12657, __changed_12657_local_12738, finch_size(D, 0))
        __changed_12657_local_12738 = glam_release!(__changed_12657_local_12738, glam_args)
        _D_prev_12658 = glam_release!(_D_prev_12658, glam_args)
        D_new = glam_release!(D_new, glam_args)
        _init_arg_12665 = glam_size(_active_12661, 0)
        __active_12661_alt_12664 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_12665[]))), Int(_init_arg_12665[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_12665[])), Finch.PlusOneVector(Int64[])))
        _init_arg_12665 = glam_release!(_init_arg_12665, glam_args)
        __active_12661_in_dense_12666 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (__active_12661_alt_12664, __active_12661_in_dense_12666, _D_prev_12660, _active_12661, _changed_12657, D, G, ) = kernel_32cc982197434e959df70db927f689d6(__active_12661_alt_12664, _D_prev_12660, _active_12661, _changed_12657, D, G, __active_12661_in_dense_12666)
        while _changed_12657[]
            _changed_12657 = glam_release!(_changed_12657, glam_args)
            _D_prev_12658 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(D, 0), ))
            (__active_12661_alt_12664, _D_prev_12658, _D_prev_12660, _active_12661, D, G, ) = kernel_73b6c95b5cc54b4d8ee7d22da7735d1a(D, __active_12661_alt_12664, _D_prev_12660, _active_12661, G, _D_prev_12658, finch_size(D, 0))
            __active_12661_in_dense_12666 = glam_release!(__active_12661_in_dense_12666, glam_args)
            __active_12661_size_12669 = glam_size(_active_12661, 0)
            _D_stored_12670 = glam_dimension_size(D, 0)
            __active_12661_est_12671 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            __active_12661_use_dense_12668 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            (__active_12661_alt_12664, __active_12661_use_dense_12668, _D_prev_12658, _D_prev_12660, _active_12661, D, G, ) = kernel_a69b7253277a47c7a7191e27b06cf2e2(_D_stored_12670, __active_12661_size_12669, __active_12661_alt_12664, _D_prev_12658, _D_prev_12660, _active_12661, D, G, __active_12661_est_12671, __active_12661_use_dense_12668)
            __active_12661_est_12671 = glam_release!(__active_12661_est_12671, glam_args)
            __active_12661_size_12669 = glam_release!(__active_12661_size_12669, glam_args)
            _D_stored_12670 = glam_release!(_D_stored_12670, glam_args)
            if __active_12661_use_dense_12668[]
                _active_12661 = glam_release!(_active_12661, glam_args)
                _active_12661 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_D_prev_12660, 0), ))
                __active_12661_nnz_count_12667 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                ___active_12661_nnz_count_12667_local_12837 = Finch.Scalar{0, Int64}(0)
                (__active_12661_alt_12664, _D_prev_12658, _D_prev_12660, _active_12661, D, G, __active_12661_nnz_count_12667, ) = kernel_f3b34c4e3e0b4ddfaa301ca8653ec9e5(_D_prev_12660, D, __active_12661_alt_12664, _D_prev_12658, G, _active_12661, __active_12661_nnz_count_12667, ___active_12661_nnz_count_12667_local_12837, finch_size(_D_prev_12660, 0))
                ___active_12661_nnz_count_12667_local_12837 = glam_release!(___active_12661_nnz_count_12667_local_12837, glam_args)
                __active_12661_use_dense_12668 = glam_release!(__active_12661_use_dense_12668, glam_args)
                __active_12661_stored_12672 = glam_nnz(_active_12661, __active_12661_nnz_count_12667, 0)
                __active_12661_nnz_count_12667 = glam_release!(__active_12661_nnz_count_12667, glam_args)
                __active_12661_size_12673 = glam_size(_active_12661, 0)
                __active_12661_use_dense_12668 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                __active_12661_to_sparse_12674 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                (__active_12661_alt_12664, __active_12661_to_sparse_12674, __active_12661_use_dense_12668, _D_prev_12658, _D_prev_12660, _active_12661, D, G, ) = kernel_a233185b32f54fc1abd80903fe952785(__active_12661_stored_12672, __active_12661_size_12673, __active_12661_alt_12664, _D_prev_12658, _D_prev_12660, _active_12661, D, G, __active_12661_use_dense_12668, __active_12661_to_sparse_12674)
                __active_12661_size_12673 = glam_release!(__active_12661_size_12673, glam_args)
                __active_12661_stored_12672 = glam_release!(__active_12661_stored_12672, glam_args)
                if __active_12661_to_sparse_12674[]
                    __active_12661_to_sparse_12674 = glam_release!(__active_12661_to_sparse_12674, glam_args)
                    __active_12661_alt_12664 = glam_release!(__active_12661_alt_12664, glam_args)
                    __active_12661_alt_12664 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_active_12661, 0), ))
                    (__active_12661_alt_12664, __active_12661_use_dense_12668, _D_prev_12658, _D_prev_12660, _active_12661, D, G, ) = kernel_0e8968a176334543bcf7eda3a17104f1(_active_12661, __active_12661_use_dense_12668, _D_prev_12658, _D_prev_12660, D, G, __active_12661_alt_12664, finch_size(_active_12661, 0))
                else
                    __active_12661_to_sparse_12674 = glam_release!(__active_12661_to_sparse_12674, glam_args)
                end
            else
                __active_12661_alt_12664 = glam_release!(__active_12661_alt_12664, glam_args)
                __active_12661_alt_12664 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_D_prev_12660, 0), ))
                (__active_12661_alt_12664, __active_12661_use_dense_12668, _D_prev_12658, _D_prev_12660, _active_12661, D, G, ) = kernel_14879463c7c7418388c99f2de10aab99(_D_prev_12660, D, __active_12661_use_dense_12668, _D_prev_12658, _active_12661, G, __active_12661_alt_12664, finch_size(_D_prev_12660, 0))
            end
            __active_12661_in_dense_12666 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            (__active_12661_alt_12664, __active_12661_in_dense_12666, __active_12661_use_dense_12668, _D_prev_12658, _D_prev_12660, _active_12661, D, G, ) = kernel_4cf04d36f38a40f3aebf20b7e0b61bb9(__active_12661_use_dense_12668, __active_12661_alt_12664, _D_prev_12658, _D_prev_12660, _active_12661, D, G, __active_12661_in_dense_12666)
            if __active_12661_use_dense_12668[]
                __active_12661_use_dense_12668 = glam_release!(__active_12661_use_dense_12668, glam_args)
                D_new = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
                (__active_12661_alt_12664, __active_12661_in_dense_12666, _D_prev_12658, _D_prev_12660, _active_12661, D, D_new, G, ) = kernel_86e0961537dc41baa913ce389eb82a04(_active_12661, D, _D_prev_12660, G, __active_12661_alt_12664, __active_12661_in_dense_12666, _D_prev_12658, D_new, finch_size(_active_12661, 0), finch_size(G, 1))
            else
                __active_12661_use_dense_12668 = glam_release!(__active_12661_use_dense_12668, glam_args)
                D_new = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
                (__active_12661_alt_12664, __active_12661_in_dense_12666, _D_prev_12658, _D_prev_12660, _active_12661, D, D_new, G, ) = kernel_62157cc3d6e24ac7b066a70b2beffc89(__active_12661_alt_12664, D, _D_prev_12660, G, __active_12661_in_dense_12666, _D_prev_12658, _active_12661, D_new, finch_size(__active_12661_alt_12664, 0), finch_size(G, 1))
            end
            _changed_12657 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            __changed_12657_local_13016 = Finch.Scalar{false, Bool}(false)
            (__active_12661_alt_12664, __active_12661_in_dense_12666, _D_prev_12660, _active_12661, _changed_12657, D, G, ) = kernel_f54b25e523cf4506bbd9b21ff501da36(D, D_new, _D_prev_12658, __active_12661_alt_12664, __active_12661_in_dense_12666, _D_prev_12660, _active_12661, G, _changed_12657, __changed_12657_local_13016, finch_size(D, 0))
            __changed_12657_local_13016 = glam_release!(__changed_12657_local_13016, glam_args)
            _D_prev_12658 = glam_release!(_D_prev_12658, glam_args)
            D_new = glam_release!(D_new, glam_args)
        end
        _changed_12657 = glam_release!(_changed_12657, glam_args)
        __active_12661_in_alt_12675 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (__active_12661_in_alt_12675, D, ) = kernel_82c1b4172d7f4ffab4670038b6b0e2fe(__active_12661_in_dense_12666, D, __active_12661_in_alt_12675)
        __active_12661_alt_12664 = glam_release!(__active_12661_alt_12664, glam_args)
        __active_12661_in_dense_12666 = glam_release!(__active_12661_in_dense_12666, glam_args)
        _D_prev_12660 = glam_release!(_D_prev_12660, glam_args)
        _active_12661 = glam_release!(_active_12661, glam_args)
        if __active_12661_in_alt_12675[]
            __active_12661_in_alt_12675 = glam_release!(__active_12661_in_alt_12675, glam_args)
        else
            __active_12661_in_alt_12675 = glam_release!(__active_12661_in_alt_12675, glam_args)
        end
        break
    end
    _changed_12657 = glam_release!(_changed_12657, glam_args)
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
