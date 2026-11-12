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
    Finch.@finch_kernel function kernel_5422e98f0b1d41bc9a7aca73aaa0f858(v0,v1,v2)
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
    Finch.@finch_kernel function kernel_e66d321e13b648febb76def72ce101a3(v0,v1,v2,v3)
        v3[] := true
        return v3,v0,v1,v2
    end
end)

# block kernel 2
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #init_arg#12659 :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#12660 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: #D_prev#12660, #init_arg#12659, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = 1
    Finch.@finch_kernel function kernel_84fea5c75d3a4ab8b89074dd048cb6ae(v0,v1,v2,v3,v4)
        v3 .= Inf
        for v8 = 1:v4
            v3[v8] <<Finch.initwrite(Inf)>>= v0[v8]
        end
        return v3,v1,v0,v2
    end
end)

# block kernel 3
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#12660 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#12661 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #changed#12657 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_nnz_count#12667 :: FiberTensorFType(ElementLevelFType(fv=0)), ##changed#12657_local#12746 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool), ##D_new_nnz_count#12667_local#12749 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: #D_prev#12660, #active#12661, #changed#12657, D, D_new, G, #D_new_nnz_count#12667
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Scalar{false, Bool}(false)
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = 1
    Finch.@finch_kernel function kernel_8b675c32f9864b38ac82e11d3217102e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v4 .= Inf
        for v15 = 1:v9
            let v16 = v0[v15]
                if !isequal(v16,Inf)
                    for v17 = 1:v9
                        v4[v17] <<min>>= (v16 + v1[v17,v15])
                    end
                end
            end
        end
        v8 .= 0
        for v18 = 1:v9
            let v19 = v4[v18]
                v8[] += !isequal(v19,Inf)
                v0[v18] <<min>>= v19
            end
        end
        v7 .= false
        for v20 = 1:v9
            v7[] |= !isequal(v0[v20],v2[v20])
        end
        v5 .= false
        v5[] := v7[]
        v6 .= 0
        v6[] := v8[]
        return v2,v3,v5,v0,v4,v1,v6
    end
end)

# block kernel 4
# arguments: #D_new_alt#12664 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#12660 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#12661 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #changed#12657 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_new_in_dense#12666 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_new_alt#12664, #D_new_in_dense#12666, #D_prev#12660, #active#12661, #changed#12657, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_179e267443bf4114923b2ccd4a6a1e1a(v0,v1,v2,v3,v4,v5,v6,v7)
        v7[] := true
        return v0,v7,v1,v2,v3,v4,v5,v6
    end
end)

# block kernel 5
# arguments: ##active#12661_alt#12676 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_new_alt#12664 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_in_dense#12666 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#12660 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#12661 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #changed#12657 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#12661_in_dense#12678 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#12661_alt#12676, ##active#12661_in_dense#12678, #D_new_alt#12664, #D_new_in_dense#12666, #D_prev#12660, #active#12661, #changed#12657, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_97aa51bb0f704e58a8dfd1092ec9c8ed(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v9[] := true
        return v0,v9,v1,v2,v3,v4,v5,v6,v7,v8
    end
end)

# block kernel 6
# arguments: ###active#12661_alt#12676_size#12682 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#12661_size#12681 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#12661_alt#12676 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_new_alt#12664 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#12660 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#12661 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#12661_est#12683 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#12661_use_dense#12680 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#12661_alt#12676, ##active#12661_use_dense#12680, #D_new_alt#12664, #D_prev#12660, #active#12661, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_c5190613c05340189888271f3a4e9b24(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v9[] := min(v0[],v1[])
        v10[] := (v9[] > (0.04 * v1[]))
        return v2,v10,v3,v4,v5,v6,v7,v8
    end
end)

# block kernel 7
# arguments: #D_prev#12660 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#12661_alt#12676 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_new_alt#12664 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#12661 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##active#12661_nnz_count#12679 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#12661_nnz_count#12679_local#12867 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##active#12661_alt#12676, #D_new_alt#12664, #D_prev#12660, #active#12661, D, D_new, G, ##active#12661_nnz_count#12679
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = 1
    Finch.@finch_kernel function kernel_a094104baff64ff2b6deb85a5ae99ac7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v8 .= 0
        for v17 = 1:v9
            let v18 = v1[v17]
                let v19 = v0[v17]
                    v6[v17] := !isequal(v19,v18)
                    v8[] += !isequal(!isequal(v19,v18),false)
                end
            end
        end
        v7 .= 0
        v7[] := v8[]
        return v2,v3,v0,v6,v1,v4,v5,v7
    end
end)

# block kernel 8
# arguments: ##active#12661_stored#12684 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#12661_size#12685 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#12661_alt#12676 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_new_alt#12664 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#12660 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#12661 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#12661_use_dense#12680 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#12661_to_sparse#12686 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#12661_alt#12676, ##active#12661_to_sparse#12686, ##active#12661_use_dense#12680, #D_new_alt#12664, #D_prev#12660, #active#12661, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_73416d65f9b7478f9127d06c34b14e09(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v9[] := (v0[] > (0.04 * v1[]))
        v10 .= false
        v10[] <<Finch.initwrite(false)>>= !(v9[])
        return v2,v10,v9,v3,v4,v5,v6,v7,v8
    end
end)

# block kernel 9
# arguments: #active#12661 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##active#12661_use_dense#12680 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_alt#12664 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#12660 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#12661_alt#12676 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##active#12661_alt#12676, ##active#12661_use_dense#12680, #D_new_alt#12664, #D_prev#12660, #active#12661, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = 1
    Finch.@finch_kernel function kernel_ae71e92a06b7433992e28031302970ef(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v7 .= false
        for v16 = 1:v8
            let v17 = v0[v16]
                if !isequal(v17,false)
                    v7[v16] <<Finch.initwrite(false)>>= v17
                end
            end
        end
        return v7,v1,v2,v3,v0,v4,v5,v6
    end
end)

# block kernel 10
# arguments: #D_prev#12660 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#12661_use_dense#12680 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_alt#12664 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #active#12661 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#12661_alt#12676 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##active#12661_alt#12676, ##active#12661_use_dense#12680, #D_new_alt#12664, #D_prev#12660, #active#12661, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = 1
    Finch.@finch_kernel function kernel_6df396de8ff344da934074c0ca0b255e(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v7 .= false
        for v16 = 1:v8
            let v17 = v1[v16]
                let v18 = v0[v16]
                    if !isequal(!isequal(v18,v17),false)
                        v7[v16] <<Finch.initwrite(false)>>= !isequal(v18,v17)
                    end
                end
            end
        end
        return v7,v2,v3,v0,v4,v1,v5,v6
    end
end)

# block kernel 11
# arguments: ##active#12661_use_dense#12680 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#12661_alt#12676 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_new_alt#12664 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#12660 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#12661 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#12661_in_dense#12678 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#12661_alt#12676, ##active#12661_in_dense#12678, ##active#12661_use_dense#12680, #D_new_alt#12664, #D_prev#12660, #active#12661, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_963b8c73fb19491ea666d2bb02d77034(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v8 .= false
        v8[] <<Finch.initwrite(false)>>= v0[]
        return v1,v8,v0,v2,v3,v4,v5,v6,v7
    end
end)

# block kernel 12
# arguments: #active#12661 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#12660 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#12661_alt#12676 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#12661_in_dense#12678 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_alt#12664 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#12661_alt#12676, ##active#12661_in_dense#12678, #D_new_alt#12664, #D_prev#12660, #active#12661, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = 1
    Finch.@finch_kernel function kernel_c68b00763dcd46a9a25d252b161191cd(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        for v16 = 1:v8
            if v0[v16]
                v2[v16] := v1[v16]
            end
        end
        return v3,v4,v5,v2,v0,v1,v6,v7
    end
end)

# block kernel 13
# arguments: ##D_new_alt#12664_size#12670 :: FiberTensorFType(ElementLevelFType(fv=0)), #D_new_size#12669 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#12661_alt#12676 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#12661_in_dense#12678 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_alt#12664 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#12660 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#12661 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_new_est#12671 :: FiberTensorFType(ElementLevelFType(fv=0)), #D_new_use_dense#12668 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#12661_alt#12676, ##active#12661_in_dense#12678, #D_new_alt#12664, #D_new_use_dense#12668, #D_prev#12660, #active#12661, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_689881870d7b40deadebb2fbcb40c0bc(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v10[] := min(v0[],v1[])
        v11[] := (v10[] > (0.04 * v1[]))
        return v2,v3,v4,v11,v5,v6,v7,v8,v9
    end
end)

# block kernel 14
# arguments: #active#12661 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#12661_alt#12676 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#12661_in_dense#12678 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_alt#12664 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#12660 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_new_nnz_count#12667 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_nnz_count#12667_local#13115 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##active#12661_alt#12676, ##active#12661_in_dense#12678, #D_new_alt#12664, #D_prev#12660, #active#12661, D, D_new, G, #D_new_nnz_count#12667
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_71c77da0423d4e73baf9221eb9514242(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v13)
        v7 .= Inf
        for v18 = 1:v10
            let v19 = v1[v18]
                let v20 = v0[v18]
                    if !isequal(v20,false)
                        if !isequal(v19,Inf)
                            for v21 = 1:v13
                                v7[v21] <<min>>= (ifelse(v20,0,Inf) + v19 + v2[v21,v18])
                            end
                        end
                    end
                end
            end
        end
        v9 .= 0
        for v22 = 1:v13
            v9[] += !isequal(v7[v22],Inf)
        end
        v8 .= 0
        v8[] := v9[]
        return v3,v4,v5,v6,v0,v1,v7,v2,v8
    end
end)

# block kernel 15
# arguments: #D_new_stored#12672 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_size#12673 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#12661_alt#12676 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#12661_in_dense#12678 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_alt#12664 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#12660 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#12661 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_new_use_dense#12668 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_to_sparse#12674 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#12661_alt#12676, ##active#12661_in_dense#12678, #D_new_alt#12664, #D_new_to_sparse#12674, #D_new_use_dense#12668, #D_prev#12660, #active#12661, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_7330829d36e54bf2b3d750c0f547f4cc(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v10[] := (v0[] > (0.04 * v1[]))
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= !(v10[])
        return v2,v3,v4,v11,v10,v5,v6,v7,v8,v9
    end
end)

# block kernel 16
# arguments: D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#12661_alt#12676 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#12661_in_dense#12678 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_use_dense#12668 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#12660 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#12661 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_new_alt#12664 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##active#12661_alt#12676, ##active#12661_in_dense#12678, #D_new_alt#12664, #D_new_use_dense#12668, #D_prev#12660, #active#12661, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = 1
    Finch.@finch_kernel function kernel_5042a5b545c84816a09037bd3e86d1b2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v8 .= Inf
        for v17 = 1:v9
            let v18 = v0[v17]
                if !isequal(v18,Inf)
                    v8[v17] <<Finch.initwrite(Inf)>>= v18
                end
            end
        end
        return v1,v2,v8,v3,v4,v5,v6,v0,v7
    end
end)

# block kernel 17
# arguments: #active#12661 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#12661_alt#12676 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#12661_in_dense#12678 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_use_dense#12668 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#12660 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_new_alt#12664 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##active#12661_alt#12676, ##active#12661_in_dense#12678, #D_new_alt#12664, #D_new_use_dense#12668, #D_prev#12660, #active#12661, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_c8136f70273047e89da1b78ef5bb5215(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v12)
        v8 .= Inf
        for v17 = 1:v9
            let v18 = v1[v17]
                let v19 = v0[v17]
                    if !isequal(v19,false)
                        if !isequal(v18,Inf)
                            for v20 = 1:v12
                                let v21 = v2[v20,v17]
                                    if !isequal((ifelse(v19,0,Inf) + v18 + v21),Inf)
                                        v8[v20] <<min>>= (ifelse(v19,0,Inf) + v18 + v21)
                                    end
                                end
                            end
                        end
                    end
                end
            end
        end
        return v3,v4,v8,v5,v6,v0,v1,v7,v2
    end
end)

# block kernel 18
# arguments: ##active#12661_alt#12676 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#12660 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#12661_in_dense#12678 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_alt#12664 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #active#12661 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#12661_alt#12676, ##active#12661_in_dense#12678, #D_new_alt#12664, #D_prev#12660, #active#12661, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = 1
    Finch.@finch_kernel function kernel_47c71ebeff744d35ba18e2615fdf701b(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        for v16 = 1:v8
            if v0[v16]
                v2[v16] := v1[v16]
            end
        end
        return v0,v3,v4,v2,v5,v1,v6,v7
    end
end)

# block kernel 19
# arguments: ##D_new_alt#12664_size#12670 :: FiberTensorFType(ElementLevelFType(fv=0)), #D_new_size#12669 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#12661_alt#12676 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#12661_in_dense#12678 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_alt#12664 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#12660 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#12661 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_new_est#12671 :: FiberTensorFType(ElementLevelFType(fv=0)), #D_new_use_dense#12668 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#12661_alt#12676, ##active#12661_in_dense#12678, #D_new_alt#12664, #D_new_use_dense#12668, #D_prev#12660, #active#12661, D, D_new, G
# reuses kernel_689881870d7b40deadebb2fbcb40c0bc

# block kernel 20
# arguments: ##active#12661_alt#12676 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#12661_in_dense#12678 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_alt#12664 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#12660 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#12661 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_new_nnz_count#12667 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_nnz_count#12667_local#13266 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##active#12661_alt#12676, ##active#12661_in_dense#12678, #D_new_alt#12664, #D_prev#12660, #active#12661, D, D_new, G, #D_new_nnz_count#12667
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_2029b3c472ff4723b103df1a5a0197e3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v13)
        v7 .= Inf
        for v18 = 1:v10
            let v19 = v1[v18]
                let v20 = v0[v18]
                    if !isequal(v20,false)
                        if !isequal(v19,Inf)
                            for v21 = 1:v13
                                v7[v21] <<min>>= (ifelse(v20,0,Inf) + v19 + v2[v21,v18])
                            end
                        end
                    end
                end
            end
        end
        v9 .= 0
        for v22 = 1:v13
            v9[] += !isequal(v7[v22],Inf)
        end
        v8 .= 0
        v8[] := v9[]
        return v0,v3,v4,v5,v6,v1,v7,v2,v8
    end
end)

# block kernel 21
# arguments: #D_new_stored#12672 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_size#12673 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#12661_alt#12676 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#12661_in_dense#12678 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_alt#12664 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#12660 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#12661 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_new_use_dense#12668 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_to_sparse#12674 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#12661_alt#12676, ##active#12661_in_dense#12678, #D_new_alt#12664, #D_new_to_sparse#12674, #D_new_use_dense#12668, #D_prev#12660, #active#12661, D, D_new, G
# reuses kernel_7330829d36e54bf2b3d750c0f547f4cc

# block kernel 22
# arguments: D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#12661_alt#12676 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#12661_in_dense#12678 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_use_dense#12668 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#12660 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#12661 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_new_alt#12664 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##active#12661_alt#12676, ##active#12661_in_dense#12678, #D_new_alt#12664, #D_new_use_dense#12668, #D_prev#12660, #active#12661, D, D_new, G
# reuses kernel_5042a5b545c84816a09037bd3e86d1b2

# block kernel 23
# arguments: ##active#12661_alt#12676 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#12661_in_dense#12678 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_use_dense#12668 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#12660 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#12661 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_new_alt#12664 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##active#12661_alt#12676, ##active#12661_in_dense#12678, #D_new_alt#12664, #D_new_use_dense#12668, #D_prev#12660, #active#12661, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_874b682358ac4132a1cf363c37a4f384(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v12)
        v8 .= Inf
        for v17 = 1:v9
            let v18 = v1[v17]
                let v19 = v0[v17]
                    if !isequal(v19,false)
                        if !isequal(v18,Inf)
                            for v20 = 1:v12
                                let v21 = v2[v20,v17]
                                    if !isequal((ifelse(v19,0,Inf) + v18 + v21),Inf)
                                        v8[v20] <<min>>= (ifelse(v19,0,Inf) + v18 + v21)
                                    end
                                end
                            end
                        end
                    end
                end
            end
        end
        return v0,v3,v8,v4,v5,v6,v1,v7,v2
    end
end)

# block kernel 24
# arguments: #D_new_use_dense#12668 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#12661_alt#12676 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#12661_in_dense#12678 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_alt#12664 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#12660 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#12661 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_new_in_dense#12666 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#12661_alt#12676, ##active#12661_in_dense#12678, #D_new_alt#12664, #D_new_in_dense#12666, #D_new_use_dense#12668, #D_prev#12660, #active#12661, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_02dd58bd0f51438f914d11ad496e3b39(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v9 .= false
        v9[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v9,v0,v4,v5,v6,v7,v8
    end
end)

# block kernel 25
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#12661_alt#12676 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#12661_in_dense#12678 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_alt#12664 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_in_dense#12666 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#12660 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#12661 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#12661_alt#12676, ##active#12661_in_dense#12678, #D_new_alt#12664, #D_new_in_dense#12666, #D_prev#12660, #active#12661, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = 1
    Finch.@finch_kernel function kernel_138deedcb841450eb939b76cb9d228a3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        for v17 = 1:v9
            v0[v17] <<min>>= v1[v17]
        end
        return v2,v3,v4,v5,v6,v7,v0,v1,v8
    end
end)

# block kernel 26
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_new_alt#12664 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#12661_alt#12676 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#12661_in_dense#12678 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_in_dense#12666 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#12660 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#12661 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#12661_alt#12676, ##active#12661_in_dense#12678, #D_new_alt#12664, #D_new_in_dense#12666, #D_prev#12660, #active#12661, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = 1
    Finch.@finch_kernel function kernel_28cd8f42b563413693361886a106d06b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        for v17 = 1:v9
            v0[v17] <<min>>= v1[v17]
        end
        return v2,v3,v1,v4,v5,v6,v0,v7,v8
    end
end)

# block kernel 27
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#12660 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#12661_alt#12676 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#12661_in_dense#12678 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_alt#12664 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_in_dense#12666 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#12661 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#12657 :: FiberTensorFType(ElementLevelFType(fv=False)), ##changed#12657_local#13439 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##active#12661_alt#12676, ##active#12661_in_dense#12678, #D_new_alt#12664, #D_new_in_dense#12666, #D_prev#12660, #active#12661, #changed#12657, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Scalar{false, Bool}(false)
        v11 = 1
    Finch.@finch_kernel function kernel_618bd9b6daf2473e8f74301d24727a90(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v10 .= false
        for v19 = 1:v11
            v10[] |= !isequal(v0[v19],v1[v19])
        end
        v9 .= false
        v9[] := v10[]
        return v2,v3,v4,v5,v1,v6,v9,v0,v7,v8
    end
end)

# block kernel 28
# arguments: #D_new_in_dense#12666 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#12661_in_dense#12678 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_new_in_alt#12675 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#12661_in_dense#12678, #D_new_in_alt#12675, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_83f50f3f34864ae89aba1e73f41d77f6(v0,v1,v2,v3)
        v3 .= false
        v3[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v3,v2
    end
end)

# block kernel 29
# arguments: ##active#12661_in_dense#12678 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#12661_in_alt#12687 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#12661_in_alt#12687, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_868ef252646349c5baef0fc34fbb482f(v0,v1,v2)
        v2 .= false
        v2[] <<Finch.initwrite(false)>>= !(v0[])
        return v2,v1
    end
end)

glam_alloc_1() = Finch.Tensor(Finch.ElementLevel(false, Vector{Bool}(undef, 1)))
const GLAM_POOL_1 = glam_pool(typeof(glam_alloc_1()))
glam_alloc_2(d1) = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Vector{Float64}(undef, d1)), d1))
const GLAM_POOL_2 = glam_pool(typeof(glam_alloc_2(1)))
glam_alloc_3() = Finch.Tensor(Finch.ElementLevel(0, Vector{Int64}(undef, 1)))
const GLAM_POOL_3 = glam_pool(typeof(glam_alloc_3()))
glam_alloc_4(d1) = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Vector{Bool}(undef, d1)), d1))
const GLAM_POOL_4 = glam_pool(typeof(glam_alloc_4(1)))
glam_alloc_5(d1) = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), d1)), d1, Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, d1), Finch.PlusOneVector(Int64[])))
const GLAM_POOL_5 = glam_pool(typeof(glam_alloc_5(1)))
glam_alloc_6(d1) = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), d1)), d1, Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, d1), Finch.PlusOneVector(Int64[])))
const GLAM_POOL_6 = glam_pool(typeof(glam_alloc_6(1)))

function sssp(G, source)
    local nG0, D, _init_arg_12659, _changed_12657, _D_prev_12660, _active_12661, __active_12661_nnz_count_12679, D_new, _D_new_nnz_count_12667, __changed_12657_local_12746, __D_new_nnz_count_12667_local_12749, _init_arg_12665, _D_new_alt_12664, _D_new_in_dense_12666, _init_arg_12677, __active_12661_alt_12676, __active_12661_in_dense_12678, __active_12661_size_12681, ___active_12661_alt_12676_size_12682, __active_12661_est_12683, __active_12661_use_dense_12680, ___active_12661_nnz_count_12679_local_12867, __active_12661_stored_12684, __active_12661_size_12685, __active_12661_to_sparse_12686, _D_new_size_12669, __D_new_alt_12664_size_12670, _D_new_est_12671, _D_new_use_dense_12668, __D_new_nnz_count_12667_local_13115, _D_new_stored_12672, _D_new_size_12673, _D_new_to_sparse_12674, __D_new_nnz_count_12667_local_13266, __changed_12657_local_13439, _D_new_in_alt_12675, __active_12661_in_alt_12687
    glam_args = (G, source, )
    nG0 = glam_size(G, 0)
    D = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(nG0[]))), Int(nG0[])))
    nG0 = glam_release!(nG0, glam_args)
    (D, G, ) = kernel_5422e98f0b1d41bc9a7aca73aaa0f858(D, source, G)
    _init_arg_12659 = glam_size(D, 0)
    _changed_12657 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_changed_12657, _init_arg_12659, D, G, ) = kernel_e66d321e13b648febb76def72ce101a3(_init_arg_12659, D, G, _changed_12657)
    while _changed_12657[]
        _changed_12657 = glam_release!(_changed_12657, glam_args)
        _D_prev_12660 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(D, 0), ))
        (_D_prev_12660, _init_arg_12659, D, G, ) = kernel_84fea5c75d3a4ab8b89074dd048cb6ae(D, _init_arg_12659, G, _D_prev_12660, finch_size(D, 0))
        _active_12661 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_12659[]))), Int(_init_arg_12659[])))
        _init_arg_12659 = glam_release!(_init_arg_12659, glam_args)
        __active_12661_nnz_count_12679 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
        __active_12661_nnz_count_12679 = glam_release!(__active_12661_nnz_count_12679, glam_args)
        D_new = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(D, 0), ))
        _changed_12657 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        _D_new_nnz_count_12667 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        __changed_12657_local_12746 = Finch.Scalar{false, Bool}(false)
        __D_new_nnz_count_12667_local_12749 = Finch.Scalar{0, Int64}(0)
        (_D_prev_12660, _active_12661, _changed_12657, D, D_new, G, _D_new_nnz_count_12667, ) = kernel_8b675c32f9864b38ac82e11d3217102e(D, G, _D_prev_12660, _active_12661, D_new, _changed_12657, _D_new_nnz_count_12667, __changed_12657_local_12746, __D_new_nnz_count_12667_local_12749, finch_size(D, 0))
        __D_new_nnz_count_12667_local_12749 = glam_release!(__D_new_nnz_count_12667_local_12749, glam_args)
        __changed_12657_local_12746 = glam_release!(__changed_12657_local_12746, glam_args)
        _D_new_nnz_count_12667 = glam_release!(_D_new_nnz_count_12667, glam_args)
        _init_arg_12665 = glam_size(D_new, 0)
        _D_new_alt_12664 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_12665[]))), Int(_init_arg_12665[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_12665[])), Finch.PlusOneVector(Int64[])))
        _init_arg_12665 = glam_release!(_init_arg_12665, glam_args)
        _D_new_in_dense_12666 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (_D_new_alt_12664, _D_new_in_dense_12666, _D_prev_12660, _active_12661, _changed_12657, D, D_new, G, ) = kernel_179e267443bf4114923b2ccd4a6a1e1a(_D_new_alt_12664, _D_prev_12660, _active_12661, _changed_12657, D, D_new, G, _D_new_in_dense_12666)
        _init_arg_12677 = glam_size(_active_12661, 0)
        __active_12661_alt_12676 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_12677[]))), Int(_init_arg_12677[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_12677[])), Finch.PlusOneVector(Int64[])))
        _init_arg_12677 = glam_release!(_init_arg_12677, glam_args)
        __active_12661_in_dense_12678 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (__active_12661_alt_12676, __active_12661_in_dense_12678, _D_new_alt_12664, _D_new_in_dense_12666, _D_prev_12660, _active_12661, _changed_12657, D, D_new, G, ) = kernel_97aa51bb0f704e58a8dfd1092ec9c8ed(__active_12661_alt_12676, _D_new_alt_12664, _D_new_in_dense_12666, _D_prev_12660, _active_12661, _changed_12657, D, D_new, G, __active_12661_in_dense_12678)
        while _changed_12657[]
            _changed_12657 = glam_release!(_changed_12657, glam_args)
            __active_12661_size_12681 = glam_size(_active_12661, 0)
            __active_12661_in_dense_12678 = glam_release!(__active_12661_in_dense_12678, glam_args)
            _D_new_in_dense_12666 = glam_release!(_D_new_in_dense_12666, glam_args)
            ___active_12661_alt_12676_size_12682 = glam_size(__active_12661_alt_12676, 0)
            __active_12661_est_12683 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            __active_12661_use_dense_12680 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            (__active_12661_alt_12676, __active_12661_use_dense_12680, _D_new_alt_12664, _D_prev_12660, _active_12661, D, D_new, G, ) = kernel_c5190613c05340189888271f3a4e9b24(___active_12661_alt_12676_size_12682, __active_12661_size_12681, __active_12661_alt_12676, _D_new_alt_12664, _D_prev_12660, _active_12661, D, D_new, G, __active_12661_est_12683, __active_12661_use_dense_12680)
            ___active_12661_alt_12676_size_12682 = glam_release!(___active_12661_alt_12676_size_12682, glam_args)
            __active_12661_est_12683 = glam_release!(__active_12661_est_12683, glam_args)
            __active_12661_size_12681 = glam_release!(__active_12661_size_12681, glam_args)
            if __active_12661_use_dense_12680[]
                _active_12661 = glam_release!(_active_12661, glam_args)
                _active_12661 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_D_prev_12660, 0), ))
                __active_12661_nnz_count_12679 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                ___active_12661_nnz_count_12679_local_12867 = Finch.Scalar{0, Int64}(0)
                (__active_12661_alt_12676, _D_new_alt_12664, _D_prev_12660, _active_12661, D, D_new, G, __active_12661_nnz_count_12679, ) = kernel_a094104baff64ff2b6deb85a5ae99ac7(_D_prev_12660, D, __active_12661_alt_12676, _D_new_alt_12664, D_new, G, _active_12661, __active_12661_nnz_count_12679, ___active_12661_nnz_count_12679_local_12867, finch_size(_D_prev_12660, 0))
                ___active_12661_nnz_count_12679_local_12867 = glam_release!(___active_12661_nnz_count_12679_local_12867, glam_args)
                __active_12661_use_dense_12680 = glam_release!(__active_12661_use_dense_12680, glam_args)
                __active_12661_stored_12684 = glam_nnz(_active_12661, __active_12661_nnz_count_12679, 0)
                __active_12661_nnz_count_12679 = glam_release!(__active_12661_nnz_count_12679, glam_args)
                __active_12661_size_12685 = glam_size(_active_12661, 0)
                __active_12661_use_dense_12680 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                __active_12661_to_sparse_12686 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                (__active_12661_alt_12676, __active_12661_to_sparse_12686, __active_12661_use_dense_12680, _D_new_alt_12664, _D_prev_12660, _active_12661, D, D_new, G, ) = kernel_73416d65f9b7478f9127d06c34b14e09(__active_12661_stored_12684, __active_12661_size_12685, __active_12661_alt_12676, _D_new_alt_12664, _D_prev_12660, _active_12661, D, D_new, G, __active_12661_use_dense_12680, __active_12661_to_sparse_12686)
                __active_12661_size_12685 = glam_release!(__active_12661_size_12685, glam_args)
                __active_12661_stored_12684 = glam_release!(__active_12661_stored_12684, glam_args)
                if __active_12661_to_sparse_12686[]
                    __active_12661_to_sparse_12686 = glam_release!(__active_12661_to_sparse_12686, glam_args)
                    __active_12661_alt_12676 = glam_release!(__active_12661_alt_12676, glam_args)
                    __active_12661_alt_12676 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_active_12661, 0), ))
                    (__active_12661_alt_12676, __active_12661_use_dense_12680, _D_new_alt_12664, _D_prev_12660, _active_12661, D, D_new, G, ) = kernel_ae71e92a06b7433992e28031302970ef(_active_12661, __active_12661_use_dense_12680, _D_new_alt_12664, _D_prev_12660, D, D_new, G, __active_12661_alt_12676, finch_size(_active_12661, 0))
                else
                    __active_12661_to_sparse_12686 = glam_release!(__active_12661_to_sparse_12686, glam_args)
                end
            else
                __active_12661_alt_12676 = glam_release!(__active_12661_alt_12676, glam_args)
                __active_12661_alt_12676 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_D_prev_12660, 0), ))
                (__active_12661_alt_12676, __active_12661_use_dense_12680, _D_new_alt_12664, _D_prev_12660, _active_12661, D, D_new, G, ) = kernel_6df396de8ff344da934074c0ca0b255e(_D_prev_12660, D, __active_12661_use_dense_12680, _D_new_alt_12664, _active_12661, D_new, G, __active_12661_alt_12676, finch_size(_D_prev_12660, 0))
            end
            __active_12661_in_dense_12678 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            (__active_12661_alt_12676, __active_12661_in_dense_12678, __active_12661_use_dense_12680, _D_new_alt_12664, _D_prev_12660, _active_12661, D, D_new, G, ) = kernel_963b8c73fb19491ea666d2bb02d77034(__active_12661_use_dense_12680, __active_12661_alt_12676, _D_new_alt_12664, _D_prev_12660, _active_12661, D, D_new, G, __active_12661_in_dense_12678)
            if __active_12661_use_dense_12680[]
                __active_12661_use_dense_12680 = glam_release!(__active_12661_use_dense_12680, glam_args)
                (__active_12661_alt_12676, __active_12661_in_dense_12678, _D_new_alt_12664, _D_prev_12660, _active_12661, D, D_new, G, ) = kernel_c68b00763dcd46a9a25d252b161191cd(_active_12661, D, _D_prev_12660, __active_12661_alt_12676, __active_12661_in_dense_12678, _D_new_alt_12664, D_new, G, finch_size(_active_12661, 0))
                _D_new_size_12669 = glam_size(D_new, 0)
                __D_new_alt_12664_size_12670 = glam_size(_D_new_alt_12664, 0)
                _D_new_est_12671 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _D_new_use_dense_12668 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                (__active_12661_alt_12676, __active_12661_in_dense_12678, _D_new_alt_12664, _D_new_use_dense_12668, _D_prev_12660, _active_12661, D, D_new, G, ) = kernel_689881870d7b40deadebb2fbcb40c0bc(__D_new_alt_12664_size_12670, _D_new_size_12669, __active_12661_alt_12676, __active_12661_in_dense_12678, _D_new_alt_12664, _D_prev_12660, _active_12661, D, D_new, G, _D_new_est_12671, _D_new_use_dense_12668)
                __D_new_alt_12664_size_12670 = glam_release!(__D_new_alt_12664_size_12670, glam_args)
                _D_new_est_12671 = glam_release!(_D_new_est_12671, glam_args)
                _D_new_size_12669 = glam_release!(_D_new_size_12669, glam_args)
                if _D_new_use_dense_12668[]
                    D_new = glam_release!(D_new, glam_args)
                    D_new = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
                    _D_new_nnz_count_12667 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __D_new_nnz_count_12667_local_13115 = Finch.Scalar{0, Int64}(0)
                    (__active_12661_alt_12676, __active_12661_in_dense_12678, _D_new_alt_12664, _D_prev_12660, _active_12661, D, D_new, G, _D_new_nnz_count_12667, ) = kernel_71c77da0423d4e73baf9221eb9514242(_active_12661, D, G, __active_12661_alt_12676, __active_12661_in_dense_12678, _D_new_alt_12664, _D_prev_12660, D_new, _D_new_nnz_count_12667, __D_new_nnz_count_12667_local_13115, finch_size(_active_12661, 0), finch_size(G, 1))
                    __D_new_nnz_count_12667_local_13115 = glam_release!(__D_new_nnz_count_12667_local_13115, glam_args)
                    _D_new_use_dense_12668 = glam_release!(_D_new_use_dense_12668, glam_args)
                    _D_new_stored_12672 = glam_nnz(D_new, _D_new_nnz_count_12667, 0)
                    _D_new_nnz_count_12667 = glam_release!(_D_new_nnz_count_12667, glam_args)
                    _D_new_size_12673 = glam_size(D_new, 0)
                    _D_new_use_dense_12668 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _D_new_to_sparse_12674 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (__active_12661_alt_12676, __active_12661_in_dense_12678, _D_new_alt_12664, _D_new_to_sparse_12674, _D_new_use_dense_12668, _D_prev_12660, _active_12661, D, D_new, G, ) = kernel_7330829d36e54bf2b3d750c0f547f4cc(_D_new_stored_12672, _D_new_size_12673, __active_12661_alt_12676, __active_12661_in_dense_12678, _D_new_alt_12664, _D_prev_12660, _active_12661, D, D_new, G, _D_new_use_dense_12668, _D_new_to_sparse_12674)
                    _D_new_size_12673 = glam_release!(_D_new_size_12673, glam_args)
                    _D_new_stored_12672 = glam_release!(_D_new_stored_12672, glam_args)
                    if _D_new_to_sparse_12674[]
                        _D_new_to_sparse_12674 = glam_release!(_D_new_to_sparse_12674, glam_args)
                        _D_new_alt_12664 = glam_release!(_D_new_alt_12664, glam_args)
                        _D_new_alt_12664 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D_new, 0), ))
                        (__active_12661_alt_12676, __active_12661_in_dense_12678, _D_new_alt_12664, _D_new_use_dense_12668, _D_prev_12660, _active_12661, D, D_new, G, ) = kernel_5042a5b545c84816a09037bd3e86d1b2(D_new, __active_12661_alt_12676, __active_12661_in_dense_12678, _D_new_use_dense_12668, _D_prev_12660, _active_12661, D, G, _D_new_alt_12664, finch_size(D_new, 0))
                    else
                        _D_new_to_sparse_12674 = glam_release!(_D_new_to_sparse_12674, glam_args)
                    end
                else
                    _D_new_alt_12664 = glam_release!(_D_new_alt_12664, glam_args)
                    _D_new_alt_12664 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(G, 1), ))
                    (__active_12661_alt_12676, __active_12661_in_dense_12678, _D_new_alt_12664, _D_new_use_dense_12668, _D_prev_12660, _active_12661, D, D_new, G, ) = kernel_c8136f70273047e89da1b78ef5bb5215(_active_12661, D, G, __active_12661_alt_12676, __active_12661_in_dense_12678, _D_new_use_dense_12668, _D_prev_12660, D_new, _D_new_alt_12664, finch_size(_active_12661, 0), finch_size(G, 1))
                end
            else
                __active_12661_use_dense_12680 = glam_release!(__active_12661_use_dense_12680, glam_args)
                (__active_12661_alt_12676, __active_12661_in_dense_12678, _D_new_alt_12664, _D_prev_12660, _active_12661, D, D_new, G, ) = kernel_47c71ebeff744d35ba18e2615fdf701b(__active_12661_alt_12676, D, _D_prev_12660, __active_12661_in_dense_12678, _D_new_alt_12664, _active_12661, D_new, G, finch_size(__active_12661_alt_12676, 0))
                _D_new_size_12669 = glam_size(D_new, 0)
                __D_new_alt_12664_size_12670 = glam_size(_D_new_alt_12664, 0)
                _D_new_est_12671 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _D_new_use_dense_12668 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                (__active_12661_alt_12676, __active_12661_in_dense_12678, _D_new_alt_12664, _D_new_use_dense_12668, _D_prev_12660, _active_12661, D, D_new, G, ) = kernel_689881870d7b40deadebb2fbcb40c0bc(__D_new_alt_12664_size_12670, _D_new_size_12669, __active_12661_alt_12676, __active_12661_in_dense_12678, _D_new_alt_12664, _D_prev_12660, _active_12661, D, D_new, G, _D_new_est_12671, _D_new_use_dense_12668)
                __D_new_alt_12664_size_12670 = glam_release!(__D_new_alt_12664_size_12670, glam_args)
                _D_new_est_12671 = glam_release!(_D_new_est_12671, glam_args)
                _D_new_size_12669 = glam_release!(_D_new_size_12669, glam_args)
                if _D_new_use_dense_12668[]
                    D_new = glam_release!(D_new, glam_args)
                    D_new = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
                    _D_new_nnz_count_12667 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __D_new_nnz_count_12667_local_13266 = Finch.Scalar{0, Int64}(0)
                    (__active_12661_alt_12676, __active_12661_in_dense_12678, _D_new_alt_12664, _D_prev_12660, _active_12661, D, D_new, G, _D_new_nnz_count_12667, ) = kernel_2029b3c472ff4723b103df1a5a0197e3(__active_12661_alt_12676, D, G, __active_12661_in_dense_12678, _D_new_alt_12664, _D_prev_12660, _active_12661, D_new, _D_new_nnz_count_12667, __D_new_nnz_count_12667_local_13266, finch_size(__active_12661_alt_12676, 0), finch_size(G, 1))
                    __D_new_nnz_count_12667_local_13266 = glam_release!(__D_new_nnz_count_12667_local_13266, glam_args)
                    _D_new_use_dense_12668 = glam_release!(_D_new_use_dense_12668, glam_args)
                    _D_new_stored_12672 = glam_nnz(D_new, _D_new_nnz_count_12667, 0)
                    _D_new_nnz_count_12667 = glam_release!(_D_new_nnz_count_12667, glam_args)
                    _D_new_size_12673 = glam_size(D_new, 0)
                    _D_new_use_dense_12668 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _D_new_to_sparse_12674 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (__active_12661_alt_12676, __active_12661_in_dense_12678, _D_new_alt_12664, _D_new_to_sparse_12674, _D_new_use_dense_12668, _D_prev_12660, _active_12661, D, D_new, G, ) = kernel_7330829d36e54bf2b3d750c0f547f4cc(_D_new_stored_12672, _D_new_size_12673, __active_12661_alt_12676, __active_12661_in_dense_12678, _D_new_alt_12664, _D_prev_12660, _active_12661, D, D_new, G, _D_new_use_dense_12668, _D_new_to_sparse_12674)
                    _D_new_size_12673 = glam_release!(_D_new_size_12673, glam_args)
                    _D_new_stored_12672 = glam_release!(_D_new_stored_12672, glam_args)
                    if _D_new_to_sparse_12674[]
                        _D_new_to_sparse_12674 = glam_release!(_D_new_to_sparse_12674, glam_args)
                        _D_new_alt_12664 = glam_release!(_D_new_alt_12664, glam_args)
                        _D_new_alt_12664 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D_new, 0), ))
                        (__active_12661_alt_12676, __active_12661_in_dense_12678, _D_new_alt_12664, _D_new_use_dense_12668, _D_prev_12660, _active_12661, D, D_new, G, ) = kernel_5042a5b545c84816a09037bd3e86d1b2(D_new, __active_12661_alt_12676, __active_12661_in_dense_12678, _D_new_use_dense_12668, _D_prev_12660, _active_12661, D, G, _D_new_alt_12664, finch_size(D_new, 0))
                    else
                        _D_new_to_sparse_12674 = glam_release!(_D_new_to_sparse_12674, glam_args)
                    end
                else
                    _D_new_alt_12664 = glam_release!(_D_new_alt_12664, glam_args)
                    _D_new_alt_12664 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(G, 1), ))
                    (__active_12661_alt_12676, __active_12661_in_dense_12678, _D_new_alt_12664, _D_new_use_dense_12668, _D_prev_12660, _active_12661, D, D_new, G, ) = kernel_874b682358ac4132a1cf363c37a4f384(__active_12661_alt_12676, D, G, __active_12661_in_dense_12678, _D_new_use_dense_12668, _D_prev_12660, _active_12661, D_new, _D_new_alt_12664, finch_size(__active_12661_alt_12676, 0), finch_size(G, 1))
                end
            end
            _D_new_in_dense_12666 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            (__active_12661_alt_12676, __active_12661_in_dense_12678, _D_new_alt_12664, _D_new_in_dense_12666, _D_new_use_dense_12668, _D_prev_12660, _active_12661, D, D_new, G, ) = kernel_02dd58bd0f51438f914d11ad496e3b39(_D_new_use_dense_12668, __active_12661_alt_12676, __active_12661_in_dense_12678, _D_new_alt_12664, _D_prev_12660, _active_12661, D, D_new, G, _D_new_in_dense_12666)
            if _D_new_use_dense_12668[]
                _D_new_use_dense_12668 = glam_release!(_D_new_use_dense_12668, glam_args)
                (__active_12661_alt_12676, __active_12661_in_dense_12678, _D_new_alt_12664, _D_new_in_dense_12666, _D_prev_12660, _active_12661, D, D_new, G, ) = kernel_138deedcb841450eb939b76cb9d228a3(D, D_new, __active_12661_alt_12676, __active_12661_in_dense_12678, _D_new_alt_12664, _D_new_in_dense_12666, _D_prev_12660, _active_12661, G, finch_size(D, 0))
            else
                _D_new_use_dense_12668 = glam_release!(_D_new_use_dense_12668, glam_args)
                (__active_12661_alt_12676, __active_12661_in_dense_12678, _D_new_alt_12664, _D_new_in_dense_12666, _D_prev_12660, _active_12661, D, D_new, G, ) = kernel_28cd8f42b563413693361886a106d06b(D, _D_new_alt_12664, __active_12661_alt_12676, __active_12661_in_dense_12678, _D_new_in_dense_12666, _D_prev_12660, _active_12661, D_new, G, finch_size(D, 0))
            end
            _changed_12657 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            __changed_12657_local_13439 = Finch.Scalar{false, Bool}(false)
            (__active_12661_alt_12676, __active_12661_in_dense_12678, _D_new_alt_12664, _D_new_in_dense_12666, _D_prev_12660, _active_12661, _changed_12657, D, D_new, G, ) = kernel_618bd9b6daf2473e8f74301d24727a90(D, _D_prev_12660, __active_12661_alt_12676, __active_12661_in_dense_12678, _D_new_alt_12664, _D_new_in_dense_12666, _active_12661, D_new, G, _changed_12657, __changed_12657_local_13439, finch_size(D, 0))
            __changed_12657_local_13439 = glam_release!(__changed_12657_local_13439, glam_args)
        end
        _changed_12657 = glam_release!(_changed_12657, glam_args)
        _D_new_in_alt_12675 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (__active_12661_in_dense_12678, _D_new_in_alt_12675, D, ) = kernel_83f50f3f34864ae89aba1e73f41d77f6(_D_new_in_dense_12666, __active_12661_in_dense_12678, D, _D_new_in_alt_12675)
        __active_12661_alt_12676 = glam_release!(__active_12661_alt_12676, glam_args)
        _D_new_alt_12664 = glam_release!(_D_new_alt_12664, glam_args)
        _D_new_in_dense_12666 = glam_release!(_D_new_in_dense_12666, glam_args)
        _D_prev_12660 = glam_release!(_D_prev_12660, glam_args)
        _active_12661 = glam_release!(_active_12661, glam_args)
        D_new = glam_release!(D_new, glam_args)
        if _D_new_in_alt_12675[]
            _D_new_in_alt_12675 = glam_release!(_D_new_in_alt_12675, glam_args)
        else
            _D_new_in_alt_12675 = glam_release!(_D_new_in_alt_12675, glam_args)
        end
        __active_12661_in_alt_12687 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (__active_12661_in_alt_12687, D, ) = kernel_868ef252646349c5baef0fc34fbb482f(__active_12661_in_dense_12678, D, __active_12661_in_alt_12687)
        __active_12661_in_dense_12678 = glam_release!(__active_12661_in_dense_12678, glam_args)
        if __active_12661_in_alt_12687[]
            __active_12661_in_alt_12687 = glam_release!(__active_12661_in_alt_12687, glam_args)
        else
            __active_12661_in_alt_12687 = glam_release!(__active_12661_in_alt_12687, glam_args)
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
