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
    Finch.@finch_kernel function kernel_eef1615c571c4b53a98b2f1dca65478a(v0,v1,v2,v3,v4)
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
# arguments: #init_arg#16402 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#16403 :: FiberTensorFType(ElementLevelFType(fv=0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#16400 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #changed#16400, #init_arg#16402, #init_arg#16403, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_c23d643d33ce4488b431b5299518a7bc(v0,v1,v2,v3,v4)
        v4[] := true
        return v4,v0,v1,v2,v3
    end
end)

# block kernel 2
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #init_arg#16402 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#16403 :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#16404 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: #D_prev#16404, #init_arg#16402, #init_arg#16403, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = 1
        v6 = 1
    Finch.@finch_kernel function kernel_8303744de9824b96878ecb29c64d237d(v0,v1,v2,v3,v4,v5,v6)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#16404 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#16405 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #changed#16400 :: FiberTensorFType(ElementLevelFType(fv=False)), ##changed#16400_local#16502 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: #D_prev#16404, #active#16405, #changed#16400, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = 1
        v8 = 1
    Finch.@finch_kernel function kernel_d6c370c0cc4d4b15858b06f6133ca2ad(v0,v1,v2,v3,v4,v5,v6,v7,v8)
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
# arguments: ##active#16405_alt#16410 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #D_prev#16404 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#16405 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #changed#16400 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#16405_in_dense#16413 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#16405_alt#16410, ##active#16405_in_dense#16413, #D_prev#16404, #active#16405, #changed#16400, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_b7f9bddca3a442d885cc3fbdfa42b05e(v0,v1,v2,v3,v4,v5,v6)
        v6[] := true
        return v0,v6,v1,v2,v3,v4,v5
    end
end)

# block kernel 5
# arguments: ###active#16405_alt#16410_size#16418 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#16405_alt#16410_size#16419 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#16405_size#16416 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#16405_size#16417 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#16405_alt#16410 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #D_prev#16404 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#16405 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#16405_est#16420 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#16405_use_dense#16415 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#16405_alt#16410, ##active#16405_use_dense#16415, #D_prev#16404, #active#16405, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_d1f125dd6a794ef997e4b55d3c98d3e4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v9[] := min((v0[] * v1[]),(v2[] * v3[]))
        v10[] := (v9[] > (0.04 * (v2[] * v3[])))
        return v4,v10,v5,v6,v7,v8
    end
end)

# block kernel 6
# arguments: #D_prev#16404 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16405_alt#16410 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16405 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##active#16405_nnz_count#16414 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#16405_nnz_count#16414_local#16593 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##active#16405_alt#16410, #D_prev#16404, #active#16405, D, G, ##active#16405_nnz_count#16414
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Scalar{0, Int64}(0)
        v7 = 1
        v8 = 1
    Finch.@finch_kernel function kernel_bf6337fbc13d44b285f23a4899cecb62(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v6 .= 0
        for v17 = 1:v7
            for v18 = 1:v8
                let v19 = v1[v18,v17]
                    let v20 = v0[v18,v17]
                        v4[v18,v17] := !isequal(v20,v19)
                        v6[] += !isequal(!isequal(v20,v19),false)
                    end
                end
            end
        end
        v5 .= 0
        v5[] := v6[]
        return v2,v0,v4,v1,v3,v5
    end
end)

# block kernel 7
# arguments: ##active#16405_stored#16421 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#16405_stored#16422 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#16405_size#16423 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#16405_size#16424 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#16405_alt#16410 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #D_prev#16404 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#16405 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#16405_use_dense#16415 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#16405_to_sparse#16425 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#16405_alt#16410, ##active#16405_to_sparse#16425, ##active#16405_use_dense#16415, #D_prev#16404, #active#16405, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_b6539c3af2cb4b7cb9296acd09dd3a8f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v9[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v10 .= false
        v10[] <<Finch.initwrite(false)>>= !(v9[])
        return v4,v10,v9,v5,v6,v7,v8
    end
end)

# block kernel 8
# arguments: #active#16405 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##active#16405_use_dense#16415 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#16404 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#16405_alt#16410 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##active#16405_alt#16410, ##active#16405_use_dense#16415, #D_prev#16404, #active#16405, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = 1
        v7 = 1
    Finch.@finch_kernel function kernel_ef0df21d0ce64d2a99308084b733a6b9(v0,v1,v2,v3,v4,v5,v6,v7)
        v5 .= false
        for v16 = 1:v6
            for v17 = 1:v7
                let v18 = v0[v17,v16]
                    if !isequal(v18,false)
                        v5[v17,v16] <<Finch.initwrite(false)>>= v18
                    end
                end
            end
        end
        return v5,v1,v2,v0,v3,v4
    end
end)

# block kernel 9
# arguments: #D_prev#16404 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16405_use_dense#16415 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#16405 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#16405_alt#16410 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##active#16405_alt#16410, ##active#16405_use_dense#16415, #D_prev#16404, #active#16405, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = 1
        v7 = 1
    Finch.@finch_kernel function kernel_00053b9c6eec4792a0c920f31179c1de(v0,v1,v2,v3,v4,v5,v6,v7)
        v5 .= false
        for v16 = 1:v6
            for v17 = 1:v7
                let v18 = v1[v17,v16]
                    let v19 = v0[v17,v16]
                        if !isequal(!isequal(v19,v18),false)
                            v5[v17,v16] <<Finch.initwrite(false)>>= !isequal(v19,v18)
                        end
                    end
                end
            end
        end
        return v5,v2,v0,v3,v1,v4
    end
end)

# block kernel 10
# arguments: ##active#16405_use_dense#16415 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#16405_alt#16410 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #D_prev#16404 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#16405 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#16405_in_dense#16413 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#16405_alt#16410, ##active#16405_in_dense#16413, ##active#16405_use_dense#16415, #D_prev#16404, #active#16405, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_065623f60b92423dbf502d0ccaf083a8(v0,v1,v2,v3,v4,v5,v6)
        v6 .= false
        v6[] <<Finch.initwrite(false)>>= v0[]
        return v1,v6,v0,v2,v3,v4,v5
    end
end)

# block kernel 11
# arguments: #active#16405 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#16404 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#16405_alt#16410 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#16405_in_dense#16413 :: FiberTensorFType(ElementLevelFType(fv=False)), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#16405_alt#16410, ##active#16405_in_dense#16413, #D_prev#16404, #active#16405, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = 1
        v8 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_fb57ec3cafaa4d88b813b43aa90d979a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v14)
        v6 .= Inf
        for v19 = 1:v7
            for v20 = 1:v8
                let v21 = v1[v20,v19]
                    let v22 = v0[v20,v19]
                        if v22
                            v2[v20,v19] := v21
                        end
                        if !isequal(v22,false)
                            if !isequal(v21,Inf)
                                for v23 = 1:v14
                                    v6[v23,v19] <<min>>= (ifelse(v22,0,Inf) + v21 + v3[v23,v20])
                                end
                            end
                        end
                    end
                end
            end
        end
        return v4,v5,v2,v0,v1,v6,v3
    end
end)

# block kernel 12
# arguments: ##active#16405_alt#16410 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#16404 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#16405_in_dense#16413 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#16405 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#16405_alt#16410, ##active#16405_in_dense#16413, #D_prev#16404, #active#16405, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = 1
        v8 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_dc4c599aeb094a5391284a4934a63027(v0,v1,v2,v3,v4,v5,v6,v7,v8,v14)
        v6 .= Inf
        for v19 = 1:v7
            for v20 = 1:v8
                let v21 = v1[v20,v19]
                    let v22 = v0[v20,v19]
                        if v22
                            v2[v20,v19] := v21
                        end
                        if !isequal(v22,false)
                            if !isequal(v21,Inf)
                                for v23 = 1:v14
                                    v6[v23,v19] <<min>>= (ifelse(v22,0,Inf) + v21 + v3[v23,v20])
                                end
                            end
                        end
                    end
                end
            end
        end
        return v0,v4,v2,v5,v1,v6,v3
    end
end)

# block kernel 13
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#16404 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16405_alt#16410 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#16405_in_dense#16413 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#16405 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#16400 :: FiberTensorFType(ElementLevelFType(fv=False)), ##changed#16400_local#16794 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##active#16405_alt#16410, ##active#16405_in_dense#16413, #D_prev#16404, #active#16405, #changed#16400, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Scalar{false, Bool}(false)
        v9 = 1
        v10 = 1
    Finch.@finch_kernel function kernel_86148e7a005b49daadac64440876808c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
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
# arguments: ##active#16405_in_dense#16413 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16405_in_alt#16426 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#16405_in_alt#16426, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_37bb64a5edad482da79b7877fdde5167(v0,v1,v2)
        v2 .= false
        v2[] <<Finch.initwrite(false)>>= !(v0[])
        return v2,v1
    end
end)

glam_alloc_1(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Vector{Float64}(undef, d1 * d2)), d2), d1))
const GLAM_POOL_1 = glam_pool(typeof(glam_alloc_1(1, 1)))
glam_alloc_2() = Finch.Tensor(Finch.ElementLevel(false, Vector{Bool}(undef, 1)))
const GLAM_POOL_2 = glam_pool(typeof(glam_alloc_2()))
glam_alloc_3() = Finch.Tensor(Finch.ElementLevel(0, Vector{Int64}(undef, 1)))
const GLAM_POOL_3 = glam_pool(typeof(glam_alloc_3()))
glam_alloc_4(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Vector{Bool}(undef, d1 * d2)), d2), d1))
const GLAM_POOL_4 = glam_pool(typeof(glam_alloc_4(1, 1)))
glam_alloc_5(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), d1 * d2)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), zeros(Bool, d1 * d2), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_5 = glam_pool(typeof(glam_alloc_5(1, 1)))

function multi_source_sssp(G, S)
    local D, _init_arg_16402, _init_arg_16403, _changed_16400, _D_prev_16404, _active_16405, __active_16405_nnz_count_16414, D_new, __changed_16400_local_16502, _init_arg_16411, _init_arg_16412, __active_16405_alt_16410, __active_16405_in_dense_16413, __active_16405_size_16416, __active_16405_size_16417, ___active_16405_alt_16410_size_16418, ___active_16405_alt_16410_size_16419, __active_16405_est_16420, __active_16405_use_dense_16415, ___active_16405_nnz_count_16414_local_16593, __active_16405_stored_16421, __active_16405_stored_16422, __active_16405_size_16423, __active_16405_size_16424, __active_16405_to_sparse_16425, __changed_16400_local_16794, __active_16405_in_alt_16426
    glam_args = (G, S, )
    D = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(S, 0), finch_size(S, 1), ))
    (D, G, ) = kernel_eef1615c571c4b53a98b2f1dca65478a(S, G, D, finch_size(S, 0), finch_size(S, 1))
    _init_arg_16402 = glam_size(D, 0)
    _init_arg_16403 = glam_size(D, 1)
    _changed_16400 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    (_changed_16400, _init_arg_16402, _init_arg_16403, D, G, ) = kernel_c23d643d33ce4488b431b5299518a7bc(_init_arg_16402, _init_arg_16403, D, G, _changed_16400)
    while _changed_16400[]
        _changed_16400 = glam_release!(_changed_16400, glam_args)
        _D_prev_16404 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
        (_D_prev_16404, _init_arg_16402, _init_arg_16403, D, G, ) = kernel_8303744de9824b96878ecb29c64d237d(D, _init_arg_16402, _init_arg_16403, G, _D_prev_16404, finch_size(D, 0), finch_size(D, 1))
        _active_16405 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_16402[]) * Int(_init_arg_16403[]))), Int(_init_arg_16403[])), Int(_init_arg_16402[])))
        _init_arg_16402 = glam_release!(_init_arg_16402, glam_args)
        _init_arg_16403 = glam_release!(_init_arg_16403, glam_args)
        __active_16405_nnz_count_16414 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
        __active_16405_nnz_count_16414 = glam_release!(__active_16405_nnz_count_16414, glam_args)
        D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
        _changed_16400 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        __changed_16400_local_16502 = Finch.Scalar{false, Bool}(false)
        (_D_prev_16404, _active_16405, _changed_16400, D, G, ) = kernel_d6c370c0cc4d4b15858b06f6133ca2ad(D, G, _D_prev_16404, _active_16405, D_new, _changed_16400, __changed_16400_local_16502, finch_size(D, 0), finch_size(D, 1))
        __changed_16400_local_16502 = glam_release!(__changed_16400_local_16502, glam_args)
        D_new = glam_release!(D_new, glam_args)
        _init_arg_16411 = glam_size(_active_16405, 0)
        _init_arg_16412 = glam_size(_active_16405, 1)
        __active_16405_alt_16410 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_16411[]) * Int(_init_arg_16412[]))), Int(_init_arg_16412[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_16411[]) + 1)), zeros(Bool, Int(_init_arg_16411[]) * Int(_init_arg_16412[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_16411[])))
        _init_arg_16411 = glam_release!(_init_arg_16411, glam_args)
        _init_arg_16412 = glam_release!(_init_arg_16412, glam_args)
        __active_16405_in_dense_16413 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (__active_16405_alt_16410, __active_16405_in_dense_16413, _D_prev_16404, _active_16405, _changed_16400, D, G, ) = kernel_b7f9bddca3a442d885cc3fbdfa42b05e(__active_16405_alt_16410, _D_prev_16404, _active_16405, _changed_16400, D, G, __active_16405_in_dense_16413)
        while _changed_16400[]
            _changed_16400 = glam_release!(_changed_16400, glam_args)
            __active_16405_size_16416 = glam_size(_active_16405, 0)
            __active_16405_in_dense_16413 = glam_release!(__active_16405_in_dense_16413, glam_args)
            __active_16405_size_16417 = glam_size(_active_16405, 1)
            ___active_16405_alt_16410_size_16418 = glam_size(__active_16405_alt_16410, 0)
            ___active_16405_alt_16410_size_16419 = glam_size(__active_16405_alt_16410, 1)
            __active_16405_est_16420 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            __active_16405_use_dense_16415 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__active_16405_alt_16410, __active_16405_use_dense_16415, _D_prev_16404, _active_16405, D, G, ) = kernel_d1f125dd6a794ef997e4b55d3c98d3e4(___active_16405_alt_16410_size_16418, ___active_16405_alt_16410_size_16419, __active_16405_size_16416, __active_16405_size_16417, __active_16405_alt_16410, _D_prev_16404, _active_16405, D, G, __active_16405_est_16420, __active_16405_use_dense_16415)
            ___active_16405_alt_16410_size_16418 = glam_release!(___active_16405_alt_16410_size_16418, glam_args)
            ___active_16405_alt_16410_size_16419 = glam_release!(___active_16405_alt_16410_size_16419, glam_args)
            __active_16405_est_16420 = glam_release!(__active_16405_est_16420, glam_args)
            __active_16405_size_16416 = glam_release!(__active_16405_size_16416, glam_args)
            __active_16405_size_16417 = glam_release!(__active_16405_size_16417, glam_args)
            if __active_16405_use_dense_16415[]
                _active_16405 = glam_release!(_active_16405, glam_args)
                _active_16405 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_D_prev_16404, 0), finch_size(_D_prev_16404, 1), ))
                __active_16405_nnz_count_16414 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                ___active_16405_nnz_count_16414_local_16593 = Finch.Scalar{0, Int64}(0)
                (__active_16405_alt_16410, _D_prev_16404, _active_16405, D, G, __active_16405_nnz_count_16414, ) = kernel_bf6337fbc13d44b285f23a4899cecb62(_D_prev_16404, D, __active_16405_alt_16410, G, _active_16405, __active_16405_nnz_count_16414, ___active_16405_nnz_count_16414_local_16593, finch_size(_D_prev_16404, 0), finch_size(_D_prev_16404, 1))
                ___active_16405_nnz_count_16414_local_16593 = glam_release!(___active_16405_nnz_count_16414_local_16593, glam_args)
                __active_16405_use_dense_16415 = glam_release!(__active_16405_use_dense_16415, glam_args)
                __active_16405_stored_16421 = glam_nnz(_active_16405, __active_16405_nnz_count_16414, 0)
                __active_16405_stored_16422 = glam_nnz(_active_16405, __active_16405_nnz_count_16414, 1)
                __active_16405_nnz_count_16414 = glam_release!(__active_16405_nnz_count_16414, glam_args)
                __active_16405_size_16423 = glam_size(_active_16405, 0)
                __active_16405_size_16424 = glam_size(_active_16405, 1)
                __active_16405_use_dense_16415 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                __active_16405_to_sparse_16425 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__active_16405_alt_16410, __active_16405_to_sparse_16425, __active_16405_use_dense_16415, _D_prev_16404, _active_16405, D, G, ) = kernel_b6539c3af2cb4b7cb9296acd09dd3a8f(__active_16405_stored_16421, __active_16405_stored_16422, __active_16405_size_16423, __active_16405_size_16424, __active_16405_alt_16410, _D_prev_16404, _active_16405, D, G, __active_16405_use_dense_16415, __active_16405_to_sparse_16425)
                __active_16405_size_16423 = glam_release!(__active_16405_size_16423, glam_args)
                __active_16405_size_16424 = glam_release!(__active_16405_size_16424, glam_args)
                __active_16405_stored_16421 = glam_release!(__active_16405_stored_16421, glam_args)
                __active_16405_stored_16422 = glam_release!(__active_16405_stored_16422, glam_args)
                if __active_16405_to_sparse_16425[]
                    __active_16405_to_sparse_16425 = glam_release!(__active_16405_to_sparse_16425, glam_args)
                    __active_16405_alt_16410 = glam_release!(__active_16405_alt_16410, glam_args)
                    __active_16405_alt_16410 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_active_16405, 0), finch_size(_active_16405, 1), ))
                    (__active_16405_alt_16410, __active_16405_use_dense_16415, _D_prev_16404, _active_16405, D, G, ) = kernel_ef0df21d0ce64d2a99308084b733a6b9(_active_16405, __active_16405_use_dense_16415, _D_prev_16404, D, G, __active_16405_alt_16410, finch_size(_active_16405, 0), finch_size(_active_16405, 1))
                else
                    __active_16405_to_sparse_16425 = glam_release!(__active_16405_to_sparse_16425, glam_args)
                end
            else
                __active_16405_alt_16410 = glam_release!(__active_16405_alt_16410, glam_args)
                __active_16405_alt_16410 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_D_prev_16404, 0), finch_size(_D_prev_16404, 1), ))
                (__active_16405_alt_16410, __active_16405_use_dense_16415, _D_prev_16404, _active_16405, D, G, ) = kernel_00053b9c6eec4792a0c920f31179c1de(_D_prev_16404, D, __active_16405_use_dense_16415, _active_16405, G, __active_16405_alt_16410, finch_size(_D_prev_16404, 0), finch_size(_D_prev_16404, 1))
            end
            __active_16405_in_dense_16413 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__active_16405_alt_16410, __active_16405_in_dense_16413, __active_16405_use_dense_16415, _D_prev_16404, _active_16405, D, G, ) = kernel_065623f60b92423dbf502d0ccaf083a8(__active_16405_use_dense_16415, __active_16405_alt_16410, _D_prev_16404, _active_16405, D, G, __active_16405_in_dense_16413)
            if __active_16405_use_dense_16415[]
                __active_16405_use_dense_16415 = glam_release!(__active_16405_use_dense_16415, glam_args)
                D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_active_16405, 0), finch_size(G, 1), ))
                (__active_16405_alt_16410, __active_16405_in_dense_16413, _D_prev_16404, _active_16405, D, D_new, G, ) = kernel_fb57ec3cafaa4d88b813b43aa90d979a(_active_16405, D, _D_prev_16404, G, __active_16405_alt_16410, __active_16405_in_dense_16413, D_new, finch_size(_active_16405, 0), finch_size(_active_16405, 1), finch_size(G, 1))
            else
                __active_16405_use_dense_16415 = glam_release!(__active_16405_use_dense_16415, glam_args)
                D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_16405_alt_16410, 0), finch_size(G, 1), ))
                (__active_16405_alt_16410, __active_16405_in_dense_16413, _D_prev_16404, _active_16405, D, D_new, G, ) = kernel_dc4c599aeb094a5391284a4934a63027(__active_16405_alt_16410, D, _D_prev_16404, G, __active_16405_in_dense_16413, _active_16405, D_new, finch_size(__active_16405_alt_16410, 0), finch_size(__active_16405_alt_16410, 1), finch_size(G, 1))
            end
            _changed_16400 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            __changed_16400_local_16794 = Finch.Scalar{false, Bool}(false)
            (__active_16405_alt_16410, __active_16405_in_dense_16413, _D_prev_16404, _active_16405, _changed_16400, D, G, ) = kernel_86148e7a005b49daadac64440876808c(D, D_new, _D_prev_16404, __active_16405_alt_16410, __active_16405_in_dense_16413, _active_16405, G, _changed_16400, __changed_16400_local_16794, finch_size(D, 0), finch_size(D, 1))
            __changed_16400_local_16794 = glam_release!(__changed_16400_local_16794, glam_args)
            D_new = glam_release!(D_new, glam_args)
        end
        _changed_16400 = glam_release!(_changed_16400, glam_args)
        __active_16405_in_alt_16426 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (__active_16405_in_alt_16426, D, ) = kernel_37bb64a5edad482da79b7877fdde5167(__active_16405_in_dense_16413, D, __active_16405_in_alt_16426)
        __active_16405_alt_16410 = glam_release!(__active_16405_alt_16410, glam_args)
        __active_16405_in_dense_16413 = glam_release!(__active_16405_in_dense_16413, glam_args)
        _D_prev_16404 = glam_release!(_D_prev_16404, glam_args)
        _active_16405 = glam_release!(_active_16405, glam_args)
        if __active_16405_in_alt_16426[]
            __active_16405_in_alt_16426 = glam_release!(__active_16405_in_alt_16426, glam_args)
        else
            __active_16405_in_alt_16426 = glam_release!(__active_16405_in_alt_16426, glam_args)
        end
        break
    end
    _changed_16400 = glam_release!(_changed_16400, glam_args)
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
