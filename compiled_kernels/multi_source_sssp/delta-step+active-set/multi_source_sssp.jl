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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #ok#10258 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#10259 :: FiberTensorFType(ElementLevelFType(fv=False)), ##ok#10258_local#10542 :: LocalScalarFType(_fill_value=StaticFill(np.True_), _element_type=finch.bool)
# produces: #condition#10259, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(true, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Scalar{true, Bool}(true)
        v7 = 1
        v8 = 1
        v9 = 1
        v10 = 1
    Finch.@finch_kernel function kernel_58f4d183eaa74b1ebd54353088d24d6b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v3 .= Inf
        for v15 = 1:v7
            for v16 = 1:v8
                v3[v16,v15] <<Finch.initwrite(Inf)>>= ifelse(v0[v16,v15],0.0,Inf)
            end
        end
        v6 .= true
        for v17 = 1:v9
            for v18 = 1:v10
                v6[] &= (0 <= v1[v18,v17])
            end
        end
        v5 .= false
        v5[] <<Finch.initwrite(false)>>= v6[]
        return v5,v3,v2,v1
    end
end)

# block kernel 1
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#10226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#10227 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##start#10227_local#10559 :: LocalScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: #delta#10226, #start#10227, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v4 = Finch.Scalar{Inf, Float64}(Inf)
        v5 = 1
        v6 = 1
    Finch.@finch_kernel function kernel_ca501776a30a417cb85bc96ea44bddf2(v0,v1,v2,v3,v4,v5,v6)
        v2[] := 2.0
        v4 .= Inf
        for v9 = 1:v5
            for v10 = 1:v6
                v4[] <<min>>= v0[v10,v9]
            end
        end
        v3 .= Inf
        v3[] := v4[]
        return v2,v3,v0,v1
    end
end)

# block kernel 2
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#10226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#10228 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #init_arg#10229 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#10230 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#10227 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #ok#10237 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#10257 :: FiberTensorFType(ElementLevelFType(fv=False)), ##delta#10226_local#10617 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##ok#10237_local#10620 :: LocalScalarFType(_fill_value=StaticFill(np.True_), _element_type=finch.bool)
# produces: #D_bucket#10228, #condition#10257, #delta#10226, #init_arg#10229, #init_arg#10230, #start#10227, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(true, Bool[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{true, Bool}(true)
        v11 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_a35ff0cae7d14f6398f0d7a6523ac499(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v9 .= 0.0
        v9[] := v1[]
        v10 .= true
        for v17 = 1:v11
            for v18 = 1:v12
                let v19 = v0[v18,v17]
                    v10[] &= Finch.or(isequal(v19,Inf),!((v9[] <= v19)))
                end
            end
        end
        v8 .= false
        v8[] <<Finch.initwrite(false)>>= v10[]
        return v2,v8,v1,v3,v4,v5,v6,v0
    end
end)

# block kernel 3
# arguments: #D_bucket#10228 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#10242 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #delta#10226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#10227 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#10238 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#10239 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#10245 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#10228, #D_reached#10242, #bucket#10238, #condition#10245, #delta#10226, #start#10227, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_8133ab5df4b84aeabed56364f9576cde(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v6[] := 0
        v7[] := 1
        v8 .= false
        v8[] <<Finch.initwrite(false)>>= (v7[] > 0)
        return v0,v1,v6,v8,v2,v3,v4,v5
    end
end)

# block kernel 4
# arguments: #start#10227 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#10238 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#10226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10242_new#10268_alt#10321 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#10242_new#10268 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#10261_alt#10304 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#10332 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10345 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#10240 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10241 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#10261 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#10228_prev#10260 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #changed#10269 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#10261_in_dense#10307 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#10242_new#10268_in_dense#10324 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#10261_nnz_count#10308 :: FiberTensorFType(ElementLevelFType(fv=0)), ##lo#10240_local#10734 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#10241_local#10737 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ###active#10261_nnz_count#10308_local#10740 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ###D_reached#10242_new#10268_alt#10321, ###D_reached#10242_new#10268_in_dense#10324, ##D_bucket#10228_prev#10260, ##D_reached#10242_new#10268, ##active#10261_alt#10304, ##active#10261_in_dense#10307, #G_stored#10332, #G_stored#10345, #active#10261, #bucket#10238, #changed#10269, #delta#10226, #hi#10241, #lo#10240, #start#10227, D, G, ##active#10261_nnz_count#10308
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Scalar{0.0, Float64}(0.0)
        v19 = Finch.Scalar{0.0, Float64}(0.0)
        v20 = Finch.Scalar{0, Int64}(0)
        v21 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_61a9d71266b843c481b88c47770fb5e7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v18 .= 0.0
        v18[] := v10[]
        v19 .= 0.0
        v19[] := v11[]
        v18[] := (v0[] + (v1[] * v2[]))
        v19[] := (v0[] + ((v1[] + 1) * v2[]))
        v12 .= Inf
        v20 .= 0
        v13 .= Inf
        for v35 = 1:v21
            for v36 = 1:v22
                let v37 = v3[v36,v35]
                    v12[v36,v35] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v37 >= v18[]),(v37 < v19[])),v37,Inf)
                    v20[] += !isequal(ifelse(Finch.and((v37 >= v18[]),(v37 < v19[])),v37,Inf),Inf)
                    v13[v36,v35] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v37 >= v18[]),(v37 < v19[])),v37,Inf)
                end
            end
        end
        v14[] := true
        v15[] := true
        v16[] := true
        v10 .= 0.0
        v10[] := v18[]
        v11 .= 0.0
        v11[] := v19[]
        v17 .= 0
        v17[] := v20[]
        return v4,v16,v13,v5,v6,v15,v7,v8,v12,v1,v14,v2,v11,v10,v0,v3,v9,v17
    end
end)

# block kernel 5
# arguments: ##active#10261_stored#10329 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#10261_stored#10330 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#10331 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#10332 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#10242_new#10268_size#10327 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#10242_new#10268_size#10328 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#10242_new#10268_alt#10321 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#10228_prev#10260 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#10242_new#10268 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#10261_alt#10304 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#10345 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#10261 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#10238 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#10226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10241 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#10240 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#10227 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10242_new#10268_est#10333 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#10242_new#10268_use_dense#10326 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#10242_new#10268_alt#10321, ###D_reached#10242_new#10268_use_dense#10326, ##D_bucket#10228_prev#10260, ##D_reached#10242_new#10268, ##active#10261_alt#10304, #G_stored#10332, #G_stored#10345, #active#10261, #bucket#10238, #delta#10226, #hi#10241, #lo#10240, #start#10227, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_65e10187d3464d5ab7afa6a98a8ac4a6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v19[] := min(((max(v0[],1) * max(min(v1[],v2[]),1)) * max(v3[],1)),(v4[] * v5[]))
        v20[] := (v19[] > (0.04 * (v4[] * v5[])))
        return v6,v20,v7,v8,v9,v3,v10,v11,v12,v13,v14,v15,v16,v17,v18
    end
end)

# block kernel 6
# arguments: #active#10261 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10242_new#10268_alt#10321 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#10228_prev#10260 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#10261_alt#10304 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#10332 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10345 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#10238 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#10226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10241 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#10240 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#10227 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#10242_new#10268 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10242_new#10268_nnz_count#10325 :: FiberTensorFType(ElementLevelFType(fv=0)), ####D_reached#10242_new#10268_nnz_count#10325_local#10884 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ###D_reached#10242_new#10268_alt#10321, ##D_bucket#10228_prev#10260, ##D_reached#10242_new#10268, ##active#10261_alt#10304, #G_stored#10332, #G_stored#10345, #active#10261, #bucket#10238, #delta#10226, #hi#10241, #lo#10240, #start#10227, D, G, ###D_reached#10242_new#10268_nnz_count#10325
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = 1
        v17 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_a3f011dd8cd14ce780e940f01aefc111(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v19)
        v13 .= Inf
        for v30 = 1:v16
            for v31 = 1:v17
                let v32 = v0[v31,v30]
                    if !isequal(v32,Inf)
                        for v33 = 1:v19
                            v13[v33,v30] <<min>>= (v32 + v1[v33,v31])
                        end
                    end
                end
            end
        end
        v15 .= 0
        for v34 = 1:v16
            for v35 = 1:v19
                v15[] += !isequal(v13[v35,v34],Inf)
            end
        end
        v14 .= 0
        v14[] := v15[]
        return v2,v3,v13,v4,v5,v6,v0,v7,v8,v9,v10,v11,v12,v1,v14
    end
end)

# block kernel 7
# arguments: ###D_reached#10242_new#10268_stored#10334 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#10242_new#10268_stored#10335 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#10242_new#10268_size#10336 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#10242_new#10268_size#10337 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#10242_new#10268_alt#10321 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#10228_prev#10260 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#10242_new#10268 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#10261_alt#10304 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#10332 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10345 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#10261 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#10238 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#10226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10241 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#10240 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#10227 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10242_new#10268_use_dense#10326 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#10242_new#10268_to_sparse#10338 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#10242_new#10268_alt#10321, ###D_reached#10242_new#10268_to_sparse#10338, ###D_reached#10242_new#10268_use_dense#10326, ##D_bucket#10228_prev#10260, ##D_reached#10242_new#10268, ##active#10261_alt#10304, #G_stored#10332, #G_stored#10345, #active#10261, #bucket#10238, #delta#10226, #hi#10241, #lo#10240, #start#10227, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_1b4278dec4eb46058f61ee224585e0a0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v18[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v19 .= false
        v19[] <<Finch.initwrite(false)>>= !(v18[])
        return v4,v19,v18,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17
    end
end)

# block kernel 8
# arguments: ##D_reached#10242_new#10268 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10242_new#10268_use_dense#10326 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#10228_prev#10260 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#10261_alt#10304 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#10332 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10345 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#10261 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#10238 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#10226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10241 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#10240 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#10227 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10242_new#10268_alt#10321 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#10242_new#10268_alt#10321, ###D_reached#10242_new#10268_use_dense#10326, ##D_bucket#10228_prev#10260, ##D_reached#10242_new#10268, ##active#10261_alt#10304, #G_stored#10332, #G_stored#10345, #active#10261, #bucket#10238, #delta#10226, #hi#10241, #lo#10240, #start#10227, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_9f3e1d5d3fd84a5ea380c6550d520a97(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v14 .= Inf
        for v29 = 1:v15
            for v30 = 1:v16
                let v31 = v0[v30,v29]
                    if !isequal(v31,Inf)
                        v14[v30,v29] <<Finch.initwrite(Inf)>>= v31
                    end
                end
            end
        end
        return v14,v1,v2,v0,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 9
# arguments: #active#10261 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10242_new#10268_use_dense#10326 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#10228_prev#10260 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#10242_new#10268 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#10261_alt#10304 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#10332 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10345 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#10238 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#10226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10241 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#10240 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#10227 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10242_new#10268_alt#10321 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#10242_new#10268_alt#10321, ###D_reached#10242_new#10268_use_dense#10326, ##D_bucket#10228_prev#10260, ##D_reached#10242_new#10268, ##active#10261_alt#10304, #G_stored#10332, #G_stored#10345, #active#10261, #bucket#10238, #delta#10226, #hi#10241, #lo#10240, #start#10227, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = 1
        v16 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_71d2167d07064256b0e26235f2df3dd7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18)
        v14 .= Inf
        for v29 = 1:v15
            for v30 = 1:v16
                let v31 = v0[v30,v29]
                    if !isequal(v31,Inf)
                        for v32 = 1:v18
                            let v33 = v1[v32,v30]
                                if !isequal((v31 + v33),Inf)
                                    v14[v32,v29] <<min>>= (v31 + v33)
                                end
                            end
                        end
                    end
                end
            end
        end
        return v14,v2,v3,v4,v5,v6,v7,v0,v8,v9,v10,v11,v12,v13,v1
    end
end)

# block kernel 10
# arguments: ###D_reached#10242_new#10268_use_dense#10326 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#10242_new#10268_alt#10321 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#10228_prev#10260 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#10242_new#10268 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#10261_alt#10304 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#10332 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10345 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#10261 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#10238 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#10226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10241 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#10240 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#10227 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10242_new#10268_in_dense#10324 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#10242_new#10268_alt#10321, ###D_reached#10242_new#10268_in_dense#10324, ##D_bucket#10228_prev#10260, ##D_reached#10242_new#10268, ##active#10261_alt#10304, #G_stored#10332, #G_stored#10345, #active#10261, #bucket#10238, #delta#10226, #hi#10241, #lo#10240, #start#10227, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_44e144976b6f4d44a2245120da60655a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= v0[]
        return v1,v15,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 11
# arguments: ###active#10261_alt#10304_size#10342 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#10261_alt#10304_stored#10343 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#10344 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#10345 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#10242_new#10268_size#10340 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#10242_new#10268_size#10341 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#10242_new#10268_alt#10321 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#10228_prev#10260 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#10242_new#10268 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#10261_alt#10304 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#10332 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#10261 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#10238 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#10226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10241 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#10240 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#10227 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10242_new#10268_est#10346 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#10242_new#10268_use_dense#10339 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#10242_new#10268_alt#10321, ###D_reached#10242_new#10268_use_dense#10339, ##D_bucket#10228_prev#10260, ##D_reached#10242_new#10268, ##active#10261_alt#10304, #G_stored#10332, #G_stored#10345, #active#10261, #bucket#10238, #delta#10226, #hi#10241, #lo#10240, #start#10227, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_beaebe4393e6410fa2291517ce386aa3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v19[] := min(((max(v0[],1) * max(min(v1[],v2[]),1)) * max(v3[],1)),(v4[] * v5[]))
        v20[] := (v19[] > (0.04 * (v4[] * v5[])))
        return v6,v20,v7,v8,v9,v10,v3,v11,v12,v13,v14,v15,v16,v17,v18
    end
end)

# block kernel 12
# arguments: ##active#10261_alt#10304 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10242_new#10268_alt#10321 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#10228_prev#10260 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#10332 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10345 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#10261 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#10238 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#10226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10241 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#10240 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#10227 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#10242_new#10268 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10242_new#10268_nnz_count#10325 :: FiberTensorFType(ElementLevelFType(fv=0)), ####D_reached#10242_new#10268_nnz_count#10325_local#11185 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ###D_reached#10242_new#10268_alt#10321, ##D_bucket#10228_prev#10260, ##D_reached#10242_new#10268, ##active#10261_alt#10304, #G_stored#10332, #G_stored#10345, #active#10261, #bucket#10238, #delta#10226, #hi#10241, #lo#10240, #start#10227, D, G, ###D_reached#10242_new#10268_nnz_count#10325
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = 1
        v17 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_3cc59d3356f74e9b941d88248c0a0b11(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v19)
        v13 .= Inf
        for v30 = 1:v16
            for v31 = 1:v17
                let v32 = v0[v31,v30]
                    if !isequal(v32,Inf)
                        for v33 = 1:v19
                            v13[v33,v30] <<min>>= (v32 + v1[v33,v31])
                        end
                    end
                end
            end
        end
        v15 .= 0
        for v34 = 1:v16
            for v35 = 1:v19
                v15[] += !isequal(v13[v35,v34],Inf)
            end
        end
        v14 .= 0
        v14[] := v15[]
        return v2,v3,v13,v0,v4,v5,v6,v7,v8,v9,v10,v11,v12,v1,v14
    end
end)

# block kernel 13
# arguments: ###D_reached#10242_new#10268_stored#10347 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#10242_new#10268_stored#10348 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#10242_new#10268_size#10349 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#10242_new#10268_size#10350 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#10242_new#10268_alt#10321 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#10228_prev#10260 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#10242_new#10268 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#10261_alt#10304 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#10332 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10345 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#10261 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#10238 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#10226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10241 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#10240 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#10227 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10242_new#10268_use_dense#10339 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#10242_new#10268_to_sparse#10351 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#10242_new#10268_alt#10321, ###D_reached#10242_new#10268_to_sparse#10351, ###D_reached#10242_new#10268_use_dense#10339, ##D_bucket#10228_prev#10260, ##D_reached#10242_new#10268, ##active#10261_alt#10304, #G_stored#10332, #G_stored#10345, #active#10261, #bucket#10238, #delta#10226, #hi#10241, #lo#10240, #start#10227, D, G
# reuses kernel_1b4278dec4eb46058f61ee224585e0a0

# block kernel 14
# arguments: ##D_reached#10242_new#10268 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10242_new#10268_use_dense#10339 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#10228_prev#10260 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#10261_alt#10304 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#10332 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10345 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#10261 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#10238 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#10226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10241 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#10240 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#10227 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10242_new#10268_alt#10321 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#10242_new#10268_alt#10321, ###D_reached#10242_new#10268_use_dense#10339, ##D_bucket#10228_prev#10260, ##D_reached#10242_new#10268, ##active#10261_alt#10304, #G_stored#10332, #G_stored#10345, #active#10261, #bucket#10238, #delta#10226, #hi#10241, #lo#10240, #start#10227, D, G
# reuses kernel_9f3e1d5d3fd84a5ea380c6550d520a97

# block kernel 15
# arguments: ##active#10261_alt#10304 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10242_new#10268_use_dense#10339 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#10228_prev#10260 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#10242_new#10268 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#10332 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10345 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#10261 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#10238 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#10226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10241 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#10240 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#10227 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10242_new#10268_alt#10321 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#10242_new#10268_alt#10321, ###D_reached#10242_new#10268_use_dense#10339, ##D_bucket#10228_prev#10260, ##D_reached#10242_new#10268, ##active#10261_alt#10304, #G_stored#10332, #G_stored#10345, #active#10261, #bucket#10238, #delta#10226, #hi#10241, #lo#10240, #start#10227, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = 1
        v16 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_9b971b2a9ea04255ad3de2cae6fdf773(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18)
        v14 .= Inf
        for v29 = 1:v15
            for v30 = 1:v16
                let v31 = v0[v30,v29]
                    if !isequal(v31,Inf)
                        for v32 = 1:v18
                            let v33 = v1[v32,v30]
                                if !isequal((v31 + v33),Inf)
                                    v14[v32,v29] <<min>>= (v31 + v33)
                                end
                            end
                        end
                    end
                end
            end
        end
        return v14,v2,v3,v4,v0,v5,v6,v7,v8,v9,v10,v11,v12,v13,v1
    end
end)

# block kernel 16
# arguments: ###D_reached#10242_new#10268_use_dense#10339 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#10242_new#10268_alt#10321 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#10228_prev#10260 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#10242_new#10268 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#10261_alt#10304 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#10332 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10345 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#10261 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#10238 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#10226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10241 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#10240 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#10227 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10242_new#10268_in_dense#10324 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#10242_new#10268_alt#10321, ###D_reached#10242_new#10268_in_dense#10324, ##D_bucket#10228_prev#10260, ##D_reached#10242_new#10268, ##active#10261_alt#10304, #G_stored#10332, #G_stored#10345, #active#10261, #bucket#10238, #delta#10226, #hi#10241, #lo#10240, #start#10227, D, G
# reuses kernel_44e144976b6f4d44a2245120da60655a

# block kernel 17
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#10242_new#10268 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10242_new#10268_alt#10321 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10242_new#10268_in_dense#10324 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#10228_prev#10260 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#10261_alt#10304 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#10332 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10345 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#10261 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#10238 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#10226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10241 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#10240 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#10227 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#10242_new#10268_alt#10321, ###D_reached#10242_new#10268_in_dense#10324, ##D_bucket#10228_prev#10260, ##D_reached#10242_new#10268, ##active#10261_alt#10304, #G_stored#10332, #G_stored#10345, #active#10261, #bucket#10238, #delta#10226, #hi#10241, #lo#10240, #start#10227, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_68336faed83640b986e2868d139055c6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        for v29 = 1:v15
            for v30 = 1:v16
                v0[v30,v29] <<min>>= v1[v30,v29]
            end
        end
        return v2,v3,v4,v1,v5,v6,v7,v8,v9,v10,v11,v12,v13,v0,v14
    end
end)

# block kernel 18
# arguments: ###D_reached#10242_new#10268_stored#10312 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#10242_new#10268_stored#10313 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#10261_size#10310 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#10261_size#10311 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#10242_new#10268_alt#10321 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10242_new#10268_in_dense#10324 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#10228_prev#10260 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#10242_new#10268 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#10261_alt#10304 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#10332 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10345 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#10261 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#10238 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#10226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10241 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#10240 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#10227 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#10261_est#10314 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#10261_use_dense#10309 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#10242_new#10268_alt#10321, ###D_reached#10242_new#10268_in_dense#10324, ##D_bucket#10228_prev#10260, ##D_reached#10242_new#10268, ##active#10261_alt#10304, ##active#10261_use_dense#10309, #G_stored#10332, #G_stored#10345, #active#10261, #bucket#10238, #delta#10226, #hi#10241, #lo#10240, #start#10227, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_fac451358a0345be8c46da0ab92ad952(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v19[] := min((v0[] * v1[]),(v2[] * v3[]))
        v20[] := (v19[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v6,v7,v8,v20,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18
    end
end)

# block kernel 19
# arguments: ##D_reached#10242_new#10268 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#10228_prev#10260 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#10240 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10241 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#10242_new#10268_alt#10321 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10242_new#10268_in_dense#10324 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#10261_alt#10304 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#10332 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10345 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#10238 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#10226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#10227 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#10261 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#10261_nnz_count#10308 :: FiberTensorFType(ElementLevelFType(fv=0)), ##lo#10240_local#11625 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#10241_local#11628 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ###active#10261_nnz_count#10308_local#11631 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ###D_reached#10242_new#10268_alt#10321, ###D_reached#10242_new#10268_in_dense#10324, ##D_bucket#10228_prev#10260, ##D_reached#10242_new#10268, ##active#10261_alt#10304, #G_stored#10332, #G_stored#10345, #active#10261, #bucket#10238, #delta#10226, #hi#10241, #lo#10240, #start#10227, D, G, ##active#10261_nnz_count#10308
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Scalar{0.0, Float64}(0.0)
        v17 = Finch.Scalar{0.0, Float64}(0.0)
        v18 = Finch.Scalar{0, Int64}(0)
        v19 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_030a1aa99e204679ade39e17341c3f65(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v16 .= 0.0
        v16[] := v3[]
        v17 .= 0.0
        v17[] := v4[]
        v14 .= Inf
        v18 .= 0
        for v33 = 1:v19
            for v34 = 1:v20
                let v35 = v2[v34,v33]
                    let v36 = v1[v34,v33]
                        let v37 = v0[v34,v33]
                            v14[v34,v33] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v37,Inf),!isequal(v36,ifelse(Finch.and((v35 >= v16[]),(v35 < v17[])),v35,Inf))),ifelse(Finch.and((v35 >= v16[]),(v35 < v17[])),v35,Inf),Inf)
                            v18[] += !isequal(ifelse(Finch.and(!isequal(v37,Inf),!isequal(v36,ifelse(Finch.and((v35 >= v16[]),(v35 < v17[])),v35,Inf))),ifelse(Finch.and((v35 >= v16[]),(v35 < v17[])),v35,Inf),Inf),Inf)
                        end
                    end
                end
            end
        end
        v15 .= 0
        v15[] := v18[]
        return v5,v6,v1,v0,v7,v8,v9,v14,v10,v11,v4,v3,v12,v2,v13,v15
    end
end)

# block kernel 20
# arguments: ##active#10261_stored#10315 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#10261_stored#10316 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#10261_size#10317 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#10261_size#10318 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#10242_new#10268_alt#10321 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10242_new#10268_in_dense#10324 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#10228_prev#10260 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#10242_new#10268 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#10261_alt#10304 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#10332 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10345 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#10261 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#10238 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#10226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10241 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#10240 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#10227 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#10261_use_dense#10309 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#10261_to_sparse#10319 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#10242_new#10268_alt#10321, ###D_reached#10242_new#10268_in_dense#10324, ##D_bucket#10228_prev#10260, ##D_reached#10242_new#10268, ##active#10261_alt#10304, ##active#10261_to_sparse#10319, ##active#10261_use_dense#10309, #G_stored#10332, #G_stored#10345, #active#10261, #bucket#10238, #delta#10226, #hi#10241, #lo#10240, #start#10227, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v20 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_ca334cb7d5f24dbd8220dce887aff1c2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v19[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v20 .= false
        v20[] <<Finch.initwrite(false)>>= !(v19[])
        return v4,v5,v6,v7,v8,v20,v19,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18
    end
end)

# block kernel 21
# arguments: #active#10261 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10242_new#10268_alt#10321 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10242_new#10268_in_dense#10324 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#10228_prev#10260 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#10242_new#10268 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#10261_use_dense#10309 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#10332 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10345 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#10238 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#10226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10241 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#10240 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#10227 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#10261_alt#10304 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#10242_new#10268_alt#10321, ###D_reached#10242_new#10268_in_dense#10324, ##D_bucket#10228_prev#10260, ##D_reached#10242_new#10268, ##active#10261_alt#10304, ##active#10261_use_dense#10309, #G_stored#10332, #G_stored#10345, #active#10261, #bucket#10238, #delta#10226, #hi#10241, #lo#10240, #start#10227, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_594302dcc8ba4c5b90970695c9fc9b88(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v15 .= Inf
        for v30 = 1:v16
            for v31 = 1:v17
                let v32 = v0[v31,v30]
                    if !isequal(v32,Inf)
                        v15[v31,v30] <<Finch.initwrite(Inf)>>= v32
                    end
                end
            end
        end
        return v1,v2,v3,v4,v15,v5,v6,v7,v0,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 22
# arguments: ##D_reached#10242_new#10268 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#10228_prev#10260 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#10240 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10241 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#10242_new#10268_alt#10321 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10242_new#10268_in_dense#10324 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#10261_use_dense#10309 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#10332 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10345 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#10261 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#10238 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#10226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#10227 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#10261_alt#10304 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##lo#10240_local#11682 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#10241_local#11685 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ###D_reached#10242_new#10268_alt#10321, ###D_reached#10242_new#10268_in_dense#10324, ##D_bucket#10228_prev#10260, ##D_reached#10242_new#10268, ##active#10261_alt#10304, ##active#10261_use_dense#10309, #G_stored#10332, #G_stored#10345, #active#10261, #bucket#10238, #delta#10226, #hi#10241, #lo#10240, #start#10227, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Scalar{0.0, Float64}(0.0)
        v17 = Finch.Scalar{0.0, Float64}(0.0)
        v18 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_a5dcf83a697c4a51833fe5f29ec16cf1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v16 .= 0.0
        v16[] := v3[]
        v17 .= 0.0
        v17[] := v4[]
        v15 .= Inf
        for v32 = 1:v18
            for v33 = 1:v19
                let v34 = v2[v33,v32]
                    let v35 = v1[v33,v32]
                        let v36 = v0[v33,v32]
                            if !isequal(ifelse(Finch.and(!isequal(v36,Inf),!isequal(v35,ifelse(Finch.and((v34 >= v16[]),(v34 < v17[])),v34,Inf))),ifelse(Finch.and((v34 >= v16[]),(v34 < v17[])),v34,Inf),Inf),Inf)
                                v15[v33,v32] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v36,Inf),!isequal(v35,ifelse(Finch.and((v34 >= v16[]),(v34 < v17[])),v34,Inf))),ifelse(Finch.and((v34 >= v16[]),(v34 < v17[])),v34,Inf),Inf)
                            end
                        end
                    end
                end
            end
        end
        return v5,v6,v1,v0,v15,v7,v8,v9,v10,v11,v12,v4,v3,v13,v2,v14
    end
end)

# block kernel 23
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10242_new#10268_alt#10321 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10242_new#10268_in_dense#10324 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#10228_prev#10260 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#10242_new#10268 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#10261_alt#10304 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#10332 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10345 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#10261 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#10238 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#10226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10241 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#10240 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#10227 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#10242_new#10268_alt#10321, ###D_reached#10242_new#10268_in_dense#10324, ##D_bucket#10228_prev#10260, ##D_reached#10242_new#10268, ##active#10261_alt#10304, #G_stored#10332, #G_stored#10345, #active#10261, #bucket#10238, #delta#10226, #hi#10241, #lo#10240, #start#10227, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_7709e1aa07144685a7732f9a66800da0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        for v29 = 1:v15
            for v30 = 1:v16
                v0[v30,v29] <<min>>= v1[v30,v29]
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v0,v14
    end
end)

# block kernel 24
# arguments: ###D_reached#10242_new#10268_stored#10312 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#10242_new#10268_stored#10313 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#10261_size#10310 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#10261_size#10311 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#10242_new#10268_alt#10321 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10242_new#10268_in_dense#10324 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#10228_prev#10260 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#10242_new#10268 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#10261_alt#10304 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#10332 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10345 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#10261 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#10238 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#10226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10241 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#10240 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#10227 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#10261_est#10314 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#10261_use_dense#10309 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#10242_new#10268_alt#10321, ###D_reached#10242_new#10268_in_dense#10324, ##D_bucket#10228_prev#10260, ##D_reached#10242_new#10268, ##active#10261_alt#10304, ##active#10261_use_dense#10309, #G_stored#10332, #G_stored#10345, #active#10261, #bucket#10238, #delta#10226, #hi#10241, #lo#10240, #start#10227, D, G
# reuses kernel_fac451358a0345be8c46da0ab92ad952

# block kernel 25
# arguments: ###D_reached#10242_new#10268_alt#10321 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#10228_prev#10260 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#10240 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10241 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#10242_new#10268_in_dense#10324 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#10242_new#10268 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#10261_alt#10304 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#10332 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10345 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#10238 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#10226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#10227 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#10261 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#10261_nnz_count#10308 :: FiberTensorFType(ElementLevelFType(fv=0)), ##lo#10240_local#11896 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#10241_local#11899 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ###active#10261_nnz_count#10308_local#11902 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ###D_reached#10242_new#10268_alt#10321, ###D_reached#10242_new#10268_in_dense#10324, ##D_bucket#10228_prev#10260, ##D_reached#10242_new#10268, ##active#10261_alt#10304, #G_stored#10332, #G_stored#10345, #active#10261, #bucket#10238, #delta#10226, #hi#10241, #lo#10240, #start#10227, D, G, ##active#10261_nnz_count#10308
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Scalar{0.0, Float64}(0.0)
        v17 = Finch.Scalar{0.0, Float64}(0.0)
        v18 = Finch.Scalar{0, Int64}(0)
        v19 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_86f437c1005a4a1db1b885e84284cfa5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v16 .= 0.0
        v16[] := v3[]
        v17 .= 0.0
        v17[] := v4[]
        v14 .= Inf
        v18 .= 0
        for v33 = 1:v19
            for v34 = 1:v20
                let v35 = v2[v34,v33]
                    let v36 = v1[v34,v33]
                        let v37 = v0[v34,v33]
                            v14[v34,v33] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v37,Inf),!isequal(v36,ifelse(Finch.and((v35 >= v16[]),(v35 < v17[])),v35,Inf))),ifelse(Finch.and((v35 >= v16[]),(v35 < v17[])),v35,Inf),Inf)
                            v18[] += !isequal(ifelse(Finch.and(!isequal(v37,Inf),!isequal(v36,ifelse(Finch.and((v35 >= v16[]),(v35 < v17[])),v35,Inf))),ifelse(Finch.and((v35 >= v16[]),(v35 < v17[])),v35,Inf),Inf),Inf)
                        end
                    end
                end
            end
        end
        v15 .= 0
        v15[] := v18[]
        return v0,v5,v1,v6,v7,v8,v9,v14,v10,v11,v4,v3,v12,v2,v13,v15
    end
end)

# block kernel 26
# arguments: ##active#10261_stored#10315 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#10261_stored#10316 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#10261_size#10317 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#10261_size#10318 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#10242_new#10268_alt#10321 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10242_new#10268_in_dense#10324 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#10228_prev#10260 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#10242_new#10268 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#10261_alt#10304 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#10332 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10345 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#10261 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#10238 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#10226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10241 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#10240 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#10227 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#10261_use_dense#10309 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#10261_to_sparse#10319 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#10242_new#10268_alt#10321, ###D_reached#10242_new#10268_in_dense#10324, ##D_bucket#10228_prev#10260, ##D_reached#10242_new#10268, ##active#10261_alt#10304, ##active#10261_to_sparse#10319, ##active#10261_use_dense#10309, #G_stored#10332, #G_stored#10345, #active#10261, #bucket#10238, #delta#10226, #hi#10241, #lo#10240, #start#10227, D, G
# reuses kernel_ca334cb7d5f24dbd8220dce887aff1c2

# block kernel 27
# arguments: #active#10261 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10242_new#10268_alt#10321 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10242_new#10268_in_dense#10324 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#10228_prev#10260 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#10242_new#10268 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#10261_use_dense#10309 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#10332 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10345 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#10238 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#10226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10241 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#10240 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#10227 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#10261_alt#10304 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#10242_new#10268_alt#10321, ###D_reached#10242_new#10268_in_dense#10324, ##D_bucket#10228_prev#10260, ##D_reached#10242_new#10268, ##active#10261_alt#10304, ##active#10261_use_dense#10309, #G_stored#10332, #G_stored#10345, #active#10261, #bucket#10238, #delta#10226, #hi#10241, #lo#10240, #start#10227, D, G
# reuses kernel_594302dcc8ba4c5b90970695c9fc9b88

# block kernel 28
# arguments: ###D_reached#10242_new#10268_alt#10321 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#10228_prev#10260 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#10240 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10241 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#10242_new#10268_in_dense#10324 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#10242_new#10268 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#10261_use_dense#10309 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#10332 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10345 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#10261 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#10238 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#10226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#10227 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#10261_alt#10304 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##lo#10240_local#11953 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#10241_local#11956 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ###D_reached#10242_new#10268_alt#10321, ###D_reached#10242_new#10268_in_dense#10324, ##D_bucket#10228_prev#10260, ##D_reached#10242_new#10268, ##active#10261_alt#10304, ##active#10261_use_dense#10309, #G_stored#10332, #G_stored#10345, #active#10261, #bucket#10238, #delta#10226, #hi#10241, #lo#10240, #start#10227, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Scalar{0.0, Float64}(0.0)
        v17 = Finch.Scalar{0.0, Float64}(0.0)
        v18 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_2c87cd127026404f9ceb9e9e06510b07(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v16 .= 0.0
        v16[] := v3[]
        v17 .= 0.0
        v17[] := v4[]
        v15 .= Inf
        for v32 = 1:v18
            for v33 = 1:v19
                let v34 = v2[v33,v32]
                    let v35 = v1[v33,v32]
                        let v36 = v0[v33,v32]
                            if !isequal(ifelse(Finch.and(!isequal(v36,Inf),!isequal(v35,ifelse(Finch.and((v34 >= v16[]),(v34 < v17[])),v34,Inf))),ifelse(Finch.and((v34 >= v16[]),(v34 < v17[])),v34,Inf),Inf),Inf)
                                v15[v33,v32] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v36,Inf),!isequal(v35,ifelse(Finch.and((v34 >= v16[]),(v34 < v17[])),v34,Inf))),ifelse(Finch.and((v34 >= v16[]),(v34 < v17[])),v34,Inf),Inf)
                            end
                        end
                    end
                end
            end
        end
        return v0,v5,v1,v6,v15,v7,v8,v9,v10,v11,v12,v4,v3,v13,v2,v14
    end
end)

# block kernel 29
# arguments: ##active#10261_use_dense#10309 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#10242_new#10268_alt#10321 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10242_new#10268_in_dense#10324 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#10228_prev#10260 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#10242_new#10268 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#10261_alt#10304 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#10332 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10345 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#10261 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#10238 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#10226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10241 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#10240 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#10227 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#10261_in_dense#10307 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#10242_new#10268_alt#10321, ###D_reached#10242_new#10268_in_dense#10324, ##D_bucket#10228_prev#10260, ##D_reached#10242_new#10268, ##active#10261_alt#10304, ##active#10261_in_dense#10307, ##active#10261_use_dense#10309, #G_stored#10332, #G_stored#10345, #active#10261, #bucket#10238, #delta#10226, #hi#10241, #lo#10240, #start#10227, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_d7e6fbc044014ec7a7d8ef28356b93a6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v16,v0,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 30
# arguments: #active#10261 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#10240 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10241 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#10228_prev#10260 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10242_new#10268_alt#10321 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10242_new#10268_in_dense#10324 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#10242_new#10268 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#10261_alt#10304 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#10261_in_dense#10307 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#10332 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10345 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#10238 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#10226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#10227 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#10269 :: FiberTensorFType(ElementLevelFType(fv=False)), ##lo#10240_local#12115 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#10241_local#12118 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##changed#10269_local#12121 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ###D_reached#10242_new#10268_alt#10321, ###D_reached#10242_new#10268_in_dense#10324, ##D_bucket#10228_prev#10260, ##D_reached#10242_new#10268, ##active#10261_alt#10304, ##active#10261_in_dense#10307, #G_stored#10332, #G_stored#10345, #active#10261, #bucket#10238, #changed#10269, #delta#10226, #hi#10241, #lo#10240, #start#10227, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Scalar{0.0, Float64}(0.0)
        v18 = Finch.Scalar{0.0, Float64}(0.0)
        v19 = Finch.Scalar{false, Bool}(false)
        v20 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_43823139d715437189a09fdbf30b46cf(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v17 .= 0.0
        v17[] := v2[]
        v18 .= 0.0
        v18[] := v3[]
        v19 .= false
        for v34 = 1:v20
            for v35 = 1:v21
                let v36 = v1[v35,v34]
                    let v37 = v0[v35,v34]
                        if !isequal(v37,Inf)
                            v4[v35,v34] := ifelse(Finch.and((v36 >= v17[]),(v36 < v18[])),v36,Inf)
                        end
                        v19[] |= !isequal(v37,Inf)
                    end
                end
            end
        end
        v16 .= false
        v16[] := v19[]
        return v5,v6,v4,v7,v8,v9,v10,v11,v0,v12,v16,v13,v3,v2,v14,v1,v15
    end
end)

# block kernel 31
# arguments: ##active#10261_alt#10304 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#10240 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10241 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#10228_prev#10260 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10242_new#10268_alt#10321 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10242_new#10268_in_dense#10324 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#10242_new#10268 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#10261_in_dense#10307 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#10332 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10345 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#10261 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#10238 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#10226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#10227 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#10269 :: FiberTensorFType(ElementLevelFType(fv=False)), ##lo#10240_local#12176 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#10241_local#12179 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##changed#10269_local#12182 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ###D_reached#10242_new#10268_alt#10321, ###D_reached#10242_new#10268_in_dense#10324, ##D_bucket#10228_prev#10260, ##D_reached#10242_new#10268, ##active#10261_alt#10304, ##active#10261_in_dense#10307, #G_stored#10332, #G_stored#10345, #active#10261, #bucket#10238, #changed#10269, #delta#10226, #hi#10241, #lo#10240, #start#10227, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Scalar{0.0, Float64}(0.0)
        v18 = Finch.Scalar{0.0, Float64}(0.0)
        v19 = Finch.Scalar{false, Bool}(false)
        v20 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_5ca8c8b41a0442ed99c1b9dcb729dd75(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v17 .= 0.0
        v17[] := v2[]
        v18 .= 0.0
        v18[] := v3[]
        v19 .= false
        for v34 = 1:v20
            for v35 = 1:v21
                let v36 = v1[v35,v34]
                    let v37 = v0[v35,v34]
                        if !isequal(v37,Inf)
                            v4[v35,v34] := ifelse(Finch.and((v36 >= v17[]),(v36 < v18[])),v36,Inf)
                        end
                        v19[] |= !isequal(v37,Inf)
                    end
                end
            end
        end
        v16 .= false
        v16[] := v19[]
        return v5,v6,v4,v7,v0,v8,v9,v10,v11,v12,v16,v13,v3,v2,v14,v1,v15
    end
end)

# block kernel 32
# arguments: ##active#10261_in_dense#10307 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#10242_new#10268_alt#10321 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10242_new#10268_in_dense#10324 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#10242_new#10268 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#10261_alt#10304 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#10332 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10345 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#10238 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#10226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#10227 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#10261_in_alt#10320 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#10242_new#10268_alt#10321, ###D_reached#10242_new#10268_in_dense#10324, ##D_reached#10242_new#10268, ##active#10261_alt#10304, ##active#10261_in_alt#10320, #G_stored#10332, #G_stored#10345, #bucket#10238, #delta#10226, #start#10227, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_053d7f1403654497bcbd1417a9f1065f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v2,v3,v4,v12,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 33
# arguments: ###D_reached#10242_new#10268_in_dense#10324 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#10242_new#10268_alt#10321 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#10242_new#10268 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#10261_alt#10304 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#10332 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10345 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#10238 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#10226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#10227 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10242_new#10268_in_alt#10352 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#10242_new#10268_alt#10321, ###D_reached#10242_new#10268_in_alt#10352, ##D_reached#10242_new#10268, ##active#10261_alt#10304, #G_stored#10332, #G_stored#10345, #bucket#10238, #delta#10226, #start#10227, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_fb5d02b76b35424b8193c981d6cf2398(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v11,v2,v3,v4,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 34
# arguments: ###D_reached#10242_new#10268_alt#10321 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#10261_alt#10304 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#10332 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10345 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#10238 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#10226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#10227 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#10242_new#10268 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10242_new#10268_nnz_count#10325 :: FiberTensorFType(ElementLevelFType(fv=0)), ####D_reached#10242_new#10268_nnz_count#10325_local#12253 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ###D_reached#10242_new#10268_alt#10321, ##D_reached#10242_new#10268, ##active#10261_alt#10304, #G_stored#10332, #G_stored#10345, #bucket#10238, #delta#10226, #start#10227, D, G, ###D_reached#10242_new#10268_nnz_count#10325
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_8a80510c70774470adc175db913d927d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v9 .= Inf
        v11 .= 0
        for v22 = 1:v12
            for v23 = 1:v13
                let v24 = v0[v23,v22]
                    v9[v23,v22] <<Finch.initwrite(Inf)>>= v24
                    v11[] += !isequal(v24,Inf)
                end
            end
        end
        v10 .= 0
        v10[] := v11[]
        return v0,v9,v1,v2,v3,v4,v5,v6,v7,v8,v10
    end
end)

# block kernel 35
# arguments: #bucket#10238 :: FiberTensorFType(ElementLevelFType(fv=0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #start#10227 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#10226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#10242_new#10268_alt#10321 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#10242_new#10268 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#10261_alt#10304 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#10332 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10345 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #remaining#10239 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#10245 :: FiberTensorFType(ElementLevelFType(fv=False)), ##bucket#10238_local#12292 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64), ##start#10227_local#12295 :: LocalScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64), ##delta#10226_local#12298 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##remaining#10239_local#12301 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ###D_reached#10242_new#10268_alt#10321, ##D_reached#10242_new#10268, ##active#10261_alt#10304, #G_stored#10332, #G_stored#10345, #bucket#10238, #condition#10245, #delta#10226, #start#10227, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Scalar{Inf, Float64}(Inf)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_c96855df7cfb43fe92332fef65a635f2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v12 .= 0
        v12[] := v0[]
        v13 .= Inf
        v13[] := v2[]
        v14 .= 0.0
        v14[] := v3[]
        v12[] += 1
        v15 .= 0
        for v26 = 1:v16
            for v27 = 1:v17
                let v28 = v1[v27,v26]
                    v15[] += Finch.and((v28 >= (v13[] + (v12[] * v14[]))),!isequal(v28,Inf))
                end
            end
        end
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= (v15[] > 0)
        v0 .= 0
        v0[] := v12[]
        return v4,v5,v6,v7,v8,v0,v11,v3,v2,v1,v9
    end
end)

# block kernel 36
# arguments: #delta#10226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #init_arg#10229 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#10230 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#10227 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#10231 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#10234 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##delta#10226_local#10651 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: #G_H#10234, #G_L#10231, #delta#10226, #init_arg#10229, #init_arg#10230, #start#10227, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = 1
        v10 = 1
    Finch.@finch_kernel function kernel_30fb21a9ece34bea8764cb86e1f61825(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v8 .= 0.0
        v8[] := v0[]
        v6 .= Inf
        v7 .= Inf
        for v17 = 1:v9
            for v18 = 1:v10
                let v19 = v1[v18,v17]
                    if !isequal(ifelse(!((v8[] <= v19)),v19,Inf),Inf)
                        v6[v18,v17] <<Finch.initwrite(Inf)>>= ifelse(!((v8[] <= v19)),v19,Inf)
                    end
                    if !isequal(ifelse((v8[] <= v19),v19,Inf),Inf)
                        v7[v18,v17] <<Finch.initwrite(Inf)>>= ifelse((v8[] <= v19),v19,Inf)
                    end
                end
            end
        end
        return v7,v6,v0,v2,v3,v4,v5
    end
end)

# block kernel 37
# arguments: #D_reached#10250 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#10234 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10231 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#10226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#10227 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#10246 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#10247 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#10256 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_reached#10250, #G_H#10234, #G_L#10231, #bucket#10246, #condition#10256, #delta#10226, #start#10227, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_47a1f0853688462fa48625e1e15d22a2(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v6[] := 0
        v7[] := 1
        v8 .= false
        v8[] <<Finch.initwrite(false)>>= (v7[] > 0)
        return v0,v1,v2,v6,v8,v3,v4,v5
    end
end)

# block kernel 38
# arguments: #start#10227 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#10246 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#10226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#10250 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#10234 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10231 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#10248 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10249 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#10263 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#10228_prev#10262 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#10263_nnz_count#10357 :: FiberTensorFType(ElementLevelFType(fv=0)), ##lo#10248_local#12370 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#10249_local#12373 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ###active#10263_nnz_count#10357_local#12376 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##D_bucket#10228_prev#10262, #D_reached#10250, #G_H#10234, #G_L#10231, #active#10263, #bucket#10246, #delta#10226, #hi#10249, #lo#10248, #start#10227, D, ##active#10263_nnz_count#10357
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_2c648ad293984379888c2855ba9fa5f2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v12 .= 0.0
        v12[] := v7[]
        v13 .= 0.0
        v13[] := v8[]
        v12[] := (v0[] + (v1[] * v2[]))
        v13[] := (v0[] + ((v1[] + 1) * v2[]))
        v9 .= Inf
        v14 .= 0
        v10 .= Inf
        for v27 = 1:v15
            for v28 = 1:v16
                let v29 = v3[v28,v27]
                    v9[v28,v27] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v29 >= v12[]),(v29 < v13[])),v29,Inf)
                    v14[] += !isequal(ifelse(Finch.and((v29 >= v12[]),(v29 < v13[])),v29,Inf),Inf)
                    v10[v28,v27] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v29 >= v12[]),(v29 < v13[])),v29,Inf)
                end
            end
        end
        v7 .= 0.0
        v7[] := v12[]
        v8 .= 0.0
        v8[] := v13[]
        v11 .= 0
        v11[] := v14[]
        return v10,v4,v5,v6,v9,v1,v2,v8,v7,v0,v3,v11
    end
end)

# block kernel 39
# arguments: ##D_bucket#10228_prev#10262 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#10250_new#10284 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#10250 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#10234 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10231 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#10263 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#10246 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#10226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10249 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#10248 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#10227 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #changed#10285 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#10228_prev#10262, ##D_reached#10250_new#10284, #D_reached#10250, #G_H#10234, #G_L#10231, #active#10263, #bucket#10246, #changed#10285, #delta#10226, #hi#10249, #lo#10248, #start#10227, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_93ed3e15ebb5472083ddd1b4d04435ea(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12[] := true
        return v0,v1,v2,v3,v4,v5,v6,v12,v7,v8,v9,v10,v11
    end
end)

# block kernel 40
# arguments: ##D_bucket#10228_prev#10262 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#10250_new#10284 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#10263_alt#10353 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_reached#10250 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#10234 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10231 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#10263 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#10246 :: FiberTensorFType(ElementLevelFType(fv=0)), #changed#10285 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#10226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10249 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#10248 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#10227 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#10263_in_dense#10356 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#10228_prev#10262, ##D_reached#10250_new#10284, ##active#10263_alt#10353, ##active#10263_in_dense#10356, #D_reached#10250, #G_H#10234, #G_L#10231, #active#10263, #bucket#10246, #changed#10285, #delta#10226, #hi#10249, #lo#10248, #start#10227, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_b6df26204e024562970a0786c3ef0468(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v14[] := true
        return v0,v1,v2,v14,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 41
# arguments: ###D_reached#10250_new#10284_alt#10370 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#10228_prev#10262 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#10250_new#10284 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#10263_alt#10353 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#10263_in_dense#10356 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_reached#10250 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#10234 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10231 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#10263 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#10246 :: FiberTensorFType(ElementLevelFType(fv=0)), #changed#10285 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#10226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10249 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#10248 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#10227 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10250_new#10284_in_dense#10373 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#10250_new#10284_alt#10370, ###D_reached#10250_new#10284_in_dense#10373, ##D_bucket#10228_prev#10262, ##D_reached#10250_new#10284, ##active#10263_alt#10353, ##active#10263_in_dense#10356, #D_reached#10250, #G_H#10234, #G_L#10231, #active#10263, #bucket#10246, #changed#10285, #delta#10226, #hi#10249, #lo#10248, #start#10227, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_47d32589a78e4a89b20be1274d863440(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16[] := true
        return v0,v16,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 42
# arguments: ##active#10263_stored#10378 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#10263_stored#10379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#10231_size#10380 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_L#10231_stored#10381 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#10250_new#10284_size#10376 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#10250_new#10284_size#10377 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#10250_new#10284_alt#10370 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#10228_prev#10262 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#10250_new#10284 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10231_stored#10394 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#10263_alt#10353 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_reached#10250 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#10234 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10231 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#10263 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#10246 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#10226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10249 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#10248 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#10227 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10250_new#10284_est#10382 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#10250_new#10284_use_dense#10375 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#10250_new#10284_alt#10370, ###D_reached#10250_new#10284_use_dense#10375, ##D_bucket#10228_prev#10262, ##D_reached#10250_new#10284, ##G_L#10231_stored#10381, ##G_L#10231_stored#10394, ##active#10263_alt#10353, #D_reached#10250, #G_H#10234, #G_L#10231, #active#10263, #bucket#10246, #delta#10226, #hi#10249, #lo#10248, #start#10227, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_4bbb0cf06ff74a76a6a52419083a02b1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v21[] := min(((max(v0[],1) * max(min(v1[],v2[]),1)) * max(v3[],1)),(v4[] * v5[]))
        v22[] := (v21[] > (0.04 * (v4[] * v5[])))
        return v6,v22,v7,v8,v3,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20
    end
end)

# block kernel 43
# arguments: #active#10263 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#10231 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10250_new#10284_alt#10370 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#10228_prev#10262 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10231_stored#10381 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#10231_stored#10394 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#10263_alt#10353 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_reached#10250 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#10234 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#10246 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#10226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10249 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#10248 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#10227 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#10250_new#10284 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10250_new#10284_nnz_count#10374 :: FiberTensorFType(ElementLevelFType(fv=0)), ####D_reached#10250_new#10284_nnz_count#10374_local#12670 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ###D_reached#10250_new#10284_alt#10370, ##D_bucket#10228_prev#10262, ##D_reached#10250_new#10284, ##G_L#10231_stored#10381, ##G_L#10231_stored#10394, ##active#10263_alt#10353, #D_reached#10250, #G_H#10234, #G_L#10231, #active#10263, #bucket#10246, #delta#10226, #hi#10249, #lo#10248, #start#10227, D, ###D_reached#10250_new#10284_nnz_count#10374
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Scalar{0, Int64}(0)
        v18 = 1
        v19 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_46c9cf7e8e7c473bb28a4900eaab19d9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v21)
        v15 .= Inf
        for v36 = 1:v18
            for v37 = 1:v19
                let v38 = v0[v37,v36]
                    if !isequal(v38,Inf)
                        for v39 = 1:v21
                            v15[v39,v36] <<min>>= (v38 + v1[v39,v37])
                        end
                    end
                end
            end
        end
        v17 .= 0
        for v40 = 1:v18
            for v41 = 1:v21
                v17[] += !isequal(v15[v41,v40],Inf)
            end
        end
        v16 .= 0
        v16[] := v17[]
        return v2,v3,v15,v4,v5,v6,v7,v8,v1,v0,v9,v10,v11,v12,v13,v14,v16
    end
end)

# block kernel 44
# arguments: ###D_reached#10250_new#10284_stored#10383 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#10250_new#10284_stored#10384 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#10250_new#10284_size#10385 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#10250_new#10284_size#10386 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#10250_new#10284_alt#10370 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#10228_prev#10262 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#10250_new#10284 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10231_stored#10381 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#10231_stored#10394 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#10263_alt#10353 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_reached#10250 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#10234 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10231 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#10263 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#10246 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#10226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10249 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#10248 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#10227 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10250_new#10284_use_dense#10375 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#10250_new#10284_to_sparse#10387 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#10250_new#10284_alt#10370, ###D_reached#10250_new#10284_to_sparse#10387, ###D_reached#10250_new#10284_use_dense#10375, ##D_bucket#10228_prev#10262, ##D_reached#10250_new#10284, ##G_L#10231_stored#10381, ##G_L#10231_stored#10394, ##active#10263_alt#10353, #D_reached#10250, #G_H#10234, #G_L#10231, #active#10263, #bucket#10246, #delta#10226, #hi#10249, #lo#10248, #start#10227, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v21 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_3424ce5f3052403fb0c60dad23551cc8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v20[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v21 .= false
        v21[] <<Finch.initwrite(false)>>= !(v20[])
        return v4,v21,v20,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19
    end
end)

# block kernel 45
# arguments: ##D_reached#10250_new#10284 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10250_new#10284_use_dense#10375 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#10228_prev#10262 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10231_stored#10381 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#10231_stored#10394 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#10263_alt#10353 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_reached#10250 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#10234 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10231 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#10263 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#10246 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#10226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10249 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#10248 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#10227 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10250_new#10284_alt#10370 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#10250_new#10284_alt#10370, ###D_reached#10250_new#10284_use_dense#10375, ##D_bucket#10228_prev#10262, ##D_reached#10250_new#10284, ##G_L#10231_stored#10381, ##G_L#10231_stored#10394, ##active#10263_alt#10353, #D_reached#10250, #G_H#10234, #G_L#10231, #active#10263, #bucket#10246, #delta#10226, #hi#10249, #lo#10248, #start#10227, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_c5444ffd8042444e83b4148e4ae185a9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v16 .= Inf
        for v35 = 1:v17
            for v36 = 1:v18
                let v37 = v0[v36,v35]
                    if !isequal(v37,Inf)
                        v16[v36,v35] <<Finch.initwrite(Inf)>>= v37
                    end
                end
            end
        end
        return v16,v1,v2,v0,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 46
# arguments: #active#10263 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#10231 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10250_new#10284_use_dense#10375 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#10228_prev#10262 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#10250_new#10284 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10231_stored#10381 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#10231_stored#10394 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#10263_alt#10353 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_reached#10250 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#10234 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#10246 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#10226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10249 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#10248 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#10227 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10250_new#10284_alt#10370 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#10250_new#10284_alt#10370, ###D_reached#10250_new#10284_use_dense#10375, ##D_bucket#10228_prev#10262, ##D_reached#10250_new#10284, ##G_L#10231_stored#10381, ##G_L#10231_stored#10394, ##active#10263_alt#10353, #D_reached#10250, #G_H#10234, #G_L#10231, #active#10263, #bucket#10246, #delta#10226, #hi#10249, #lo#10248, #start#10227, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = 1
        v18 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_2e06ca0cb41c4fea9af02e011212b180(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v20)
        v16 .= Inf
        for v35 = 1:v17
            for v36 = 1:v18
                let v37 = v0[v36,v35]
                    if !isequal(v37,Inf)
                        for v38 = 1:v20
                            let v39 = v1[v38,v36]
                                if !isequal((v37 + v39),Inf)
                                    v16[v38,v35] <<min>>= (v37 + v39)
                                end
                            end
                        end
                    end
                end
            end
        end
        return v16,v2,v3,v4,v5,v6,v7,v8,v9,v1,v0,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 47
# arguments: ###D_reached#10250_new#10284_use_dense#10375 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#10250_new#10284_alt#10370 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#10228_prev#10262 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#10250_new#10284 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10231_stored#10381 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#10231_stored#10394 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#10263_alt#10353 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_reached#10250 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#10234 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10231 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#10263 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#10246 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#10226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10249 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#10248 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#10227 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10250_new#10284_in_dense#10373 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#10250_new#10284_alt#10370, ###D_reached#10250_new#10284_in_dense#10373, ##D_bucket#10228_prev#10262, ##D_reached#10250_new#10284, ##G_L#10231_stored#10381, ##G_L#10231_stored#10394, ##active#10263_alt#10353, #D_reached#10250, #G_H#10234, #G_L#10231, #active#10263, #bucket#10246, #delta#10226, #hi#10249, #lo#10248, #start#10227, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_17c16a7a12a2400ca0cacec02c5be251(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= v0[]
        return v1,v17,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 48
# arguments: ###active#10263_alt#10353_size#10391 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#10263_alt#10353_stored#10392 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#10231_size#10393 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_L#10231_stored#10394 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#10250_new#10284_size#10389 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#10250_new#10284_size#10390 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#10250_new#10284_alt#10370 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#10228_prev#10262 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#10250_new#10284 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10231_stored#10381 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#10263_alt#10353 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_reached#10250 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#10234 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10231 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#10263 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#10246 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#10226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10249 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#10248 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#10227 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10250_new#10284_est#10395 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#10250_new#10284_use_dense#10388 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#10250_new#10284_alt#10370, ###D_reached#10250_new#10284_use_dense#10388, ##D_bucket#10228_prev#10262, ##D_reached#10250_new#10284, ##G_L#10231_stored#10381, ##G_L#10231_stored#10394, ##active#10263_alt#10353, #D_reached#10250, #G_H#10234, #G_L#10231, #active#10263, #bucket#10246, #delta#10226, #hi#10249, #lo#10248, #start#10227, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_590d16bec8a44fa38815923e637a45e4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v21[] := min(((max(v0[],1) * max(min(v1[],v2[]),1)) * max(v3[],1)),(v4[] * v5[]))
        v22[] := (v21[] > (0.04 * (v4[] * v5[])))
        return v6,v22,v7,v8,v9,v3,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20
    end
end)

# block kernel 49
# arguments: ##active#10263_alt#10353 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_L#10231 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10250_new#10284_alt#10370 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#10228_prev#10262 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10231_stored#10381 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#10231_stored#10394 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_reached#10250 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#10234 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#10263 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#10246 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#10226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10249 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#10248 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#10227 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#10250_new#10284 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10250_new#10284_nnz_count#10374 :: FiberTensorFType(ElementLevelFType(fv=0)), ####D_reached#10250_new#10284_nnz_count#10374_local#13019 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ###D_reached#10250_new#10284_alt#10370, ##D_bucket#10228_prev#10262, ##D_reached#10250_new#10284, ##G_L#10231_stored#10381, ##G_L#10231_stored#10394, ##active#10263_alt#10353, #D_reached#10250, #G_H#10234, #G_L#10231, #active#10263, #bucket#10246, #delta#10226, #hi#10249, #lo#10248, #start#10227, D, ###D_reached#10250_new#10284_nnz_count#10374
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Scalar{0, Int64}(0)
        v18 = 1
        v19 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_6a8e054c5530470c846cb85adbf396e9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v21)
        v15 .= Inf
        for v36 = 1:v18
            for v37 = 1:v19
                let v38 = v0[v37,v36]
                    if !isequal(v38,Inf)
                        for v39 = 1:v21
                            v15[v39,v36] <<min>>= (v38 + v1[v39,v37])
                        end
                    end
                end
            end
        end
        v17 .= 0
        for v40 = 1:v18
            for v41 = 1:v21
                v17[] += !isequal(v15[v41,v40],Inf)
            end
        end
        v16 .= 0
        v16[] := v17[]
        return v2,v3,v15,v4,v5,v0,v6,v7,v1,v8,v9,v10,v11,v12,v13,v14,v16
    end
end)

# block kernel 50
# arguments: ###D_reached#10250_new#10284_stored#10396 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#10250_new#10284_stored#10397 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#10250_new#10284_size#10398 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#10250_new#10284_size#10399 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#10250_new#10284_alt#10370 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#10228_prev#10262 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#10250_new#10284 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10231_stored#10381 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#10231_stored#10394 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#10263_alt#10353 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_reached#10250 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#10234 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10231 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#10263 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#10246 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#10226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10249 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#10248 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#10227 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10250_new#10284_use_dense#10388 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#10250_new#10284_to_sparse#10400 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#10250_new#10284_alt#10370, ###D_reached#10250_new#10284_to_sparse#10400, ###D_reached#10250_new#10284_use_dense#10388, ##D_bucket#10228_prev#10262, ##D_reached#10250_new#10284, ##G_L#10231_stored#10381, ##G_L#10231_stored#10394, ##active#10263_alt#10353, #D_reached#10250, #G_H#10234, #G_L#10231, #active#10263, #bucket#10246, #delta#10226, #hi#10249, #lo#10248, #start#10227, D
# reuses kernel_3424ce5f3052403fb0c60dad23551cc8

# block kernel 51
# arguments: ##D_reached#10250_new#10284 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10250_new#10284_use_dense#10388 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#10228_prev#10262 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10231_stored#10381 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#10231_stored#10394 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#10263_alt#10353 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_reached#10250 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#10234 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10231 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#10263 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#10246 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#10226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10249 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#10248 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#10227 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10250_new#10284_alt#10370 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#10250_new#10284_alt#10370, ###D_reached#10250_new#10284_use_dense#10388, ##D_bucket#10228_prev#10262, ##D_reached#10250_new#10284, ##G_L#10231_stored#10381, ##G_L#10231_stored#10394, ##active#10263_alt#10353, #D_reached#10250, #G_H#10234, #G_L#10231, #active#10263, #bucket#10246, #delta#10226, #hi#10249, #lo#10248, #start#10227, D
# reuses kernel_c5444ffd8042444e83b4148e4ae185a9

# block kernel 52
# arguments: ##active#10263_alt#10353 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_L#10231 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10250_new#10284_use_dense#10388 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#10228_prev#10262 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#10250_new#10284 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10231_stored#10381 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#10231_stored#10394 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_reached#10250 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#10234 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#10263 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#10246 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#10226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10249 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#10248 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#10227 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10250_new#10284_alt#10370 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#10250_new#10284_alt#10370, ###D_reached#10250_new#10284_use_dense#10388, ##D_bucket#10228_prev#10262, ##D_reached#10250_new#10284, ##G_L#10231_stored#10381, ##G_L#10231_stored#10394, ##active#10263_alt#10353, #D_reached#10250, #G_H#10234, #G_L#10231, #active#10263, #bucket#10246, #delta#10226, #hi#10249, #lo#10248, #start#10227, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = 1
        v18 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_d6a939036e1446b59667d970f169433d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v20)
        v16 .= Inf
        for v35 = 1:v17
            for v36 = 1:v18
                let v37 = v0[v36,v35]
                    if !isequal(v37,Inf)
                        for v38 = 1:v20
                            let v39 = v1[v38,v36]
                                if !isequal((v37 + v39),Inf)
                                    v16[v38,v35] <<min>>= (v37 + v39)
                                end
                            end
                        end
                    end
                end
            end
        end
        return v16,v2,v3,v4,v5,v6,v0,v7,v8,v1,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 53
# arguments: ###D_reached#10250_new#10284_use_dense#10388 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#10250_new#10284_alt#10370 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#10228_prev#10262 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#10250_new#10284 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10231_stored#10381 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#10231_stored#10394 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#10263_alt#10353 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_reached#10250 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#10234 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10231 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#10263 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#10246 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#10226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10249 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#10248 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#10227 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10250_new#10284_in_dense#10373 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#10250_new#10284_alt#10370, ###D_reached#10250_new#10284_in_dense#10373, ##D_bucket#10228_prev#10262, ##D_reached#10250_new#10284, ##G_L#10231_stored#10381, ##G_L#10231_stored#10394, ##active#10263_alt#10353, #D_reached#10250, #G_H#10234, #G_L#10231, #active#10263, #bucket#10246, #delta#10226, #hi#10249, #lo#10248, #start#10227, D
# reuses kernel_17c16a7a12a2400ca0cacec02c5be251

# block kernel 54
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#10250_new#10284 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10250_new#10284_alt#10370 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10250_new#10284_in_dense#10373 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#10228_prev#10262 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10231_stored#10381 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#10231_stored#10394 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#10263_alt#10353 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_reached#10250 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#10234 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10231 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#10263 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#10246 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#10226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10249 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#10248 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#10227 :: FiberTensorFType(ElementLevelFType(fv=inf))
# produces: ###D_reached#10250_new#10284_alt#10370, ###D_reached#10250_new#10284_in_dense#10373, ##D_bucket#10228_prev#10262, ##D_reached#10250_new#10284, ##G_L#10231_stored#10381, ##G_L#10231_stored#10394, ##active#10263_alt#10353, #D_reached#10250, #G_H#10234, #G_L#10231, #active#10263, #bucket#10246, #delta#10226, #hi#10249, #lo#10248, #start#10227, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_8b97a94f5fd146f182fc77a0247af6f6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        for v35 = 1:v17
            for v36 = 1:v18
                v0[v36,v35] <<min>>= v1[v36,v35]
            end
        end
        return v2,v3,v4,v1,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v0
    end
end)

# block kernel 55
# arguments: ###D_reached#10250_new#10284_stored#10361 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#10250_new#10284_stored#10362 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#10263_size#10359 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#10263_size#10360 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#10250_new#10284_alt#10370 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10250_new#10284_in_dense#10373 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#10228_prev#10262 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#10250_new#10284 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10231_stored#10381 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#10231_stored#10394 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#10263_alt#10353 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_reached#10250 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#10234 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10231 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#10263 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#10246 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#10226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10249 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#10248 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#10227 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#10263_est#10363 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#10263_use_dense#10358 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#10250_new#10284_alt#10370, ###D_reached#10250_new#10284_in_dense#10373, ##D_bucket#10228_prev#10262, ##D_reached#10250_new#10284, ##G_L#10231_stored#10381, ##G_L#10231_stored#10394, ##active#10263_alt#10353, ##active#10263_use_dense#10358, #D_reached#10250, #G_H#10234, #G_L#10231, #active#10263, #bucket#10246, #delta#10226, #hi#10249, #lo#10248, #start#10227, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_1db28e612ab040bca4def295241b55b9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v21[] := min((v0[] * v1[]),(v2[] * v3[]))
        v22[] := (v21[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v6,v7,v8,v9,v10,v22,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20
    end
end)

# block kernel 56
# arguments: ##D_reached#10250_new#10284 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#10228_prev#10262 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#10248 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10249 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#10250_new#10284_alt#10370 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10250_new#10284_in_dense#10373 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_L#10231_stored#10381 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#10231_stored#10394 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#10263_alt#10353 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_reached#10250 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#10234 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10231 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#10246 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#10226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#10227 :: FiberTensorFType(ElementLevelFType(fv=inf)), #active#10263 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#10263_nnz_count#10357 :: FiberTensorFType(ElementLevelFType(fv=0)), ##lo#10248_local#13531 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#10249_local#13534 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ###active#10263_nnz_count#10357_local#13537 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ###D_reached#10250_new#10284_alt#10370, ###D_reached#10250_new#10284_in_dense#10373, ##D_bucket#10228_prev#10262, ##D_reached#10250_new#10284, ##G_L#10231_stored#10381, ##G_L#10231_stored#10394, ##active#10263_alt#10353, #D_reached#10250, #G_H#10234, #G_L#10231, #active#10263, #bucket#10246, #delta#10226, #hi#10249, #lo#10248, #start#10227, D, ##active#10263_nnz_count#10357
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Scalar{0.0, Float64}(0.0)
        v19 = Finch.Scalar{0.0, Float64}(0.0)
        v20 = Finch.Scalar{0, Int64}(0)
        v21 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_844e0c359808415fa0d85279e312c047(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v18 .= 0.0
        v18[] := v3[]
        v19 .= 0.0
        v19[] := v4[]
        v16 .= Inf
        v20 .= 0
        for v39 = 1:v21
            for v40 = 1:v22
                let v41 = v2[v40,v39]
                    let v42 = v1[v40,v39]
                        let v43 = v0[v40,v39]
                            v16[v40,v39] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v43,Inf),!isequal(v42,ifelse(Finch.and((v41 >= v18[]),(v41 < v19[])),v41,Inf))),ifelse(Finch.and((v41 >= v18[]),(v41 < v19[])),v41,Inf),Inf)
                            v20[] += !isequal(ifelse(Finch.and(!isequal(v43,Inf),!isequal(v42,ifelse(Finch.and((v41 >= v18[]),(v41 < v19[])),v41,Inf))),ifelse(Finch.and((v41 >= v18[]),(v41 < v19[])),v41,Inf),Inf),Inf)
                        end
                    end
                end
            end
        end
        v17 .= 0
        v17[] := v20[]
        return v5,v6,v1,v0,v7,v8,v9,v10,v11,v12,v16,v13,v14,v4,v3,v15,v2,v17
    end
end)

# block kernel 57
# arguments: ##active#10263_stored#10364 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#10263_stored#10365 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#10263_size#10366 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#10263_size#10367 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#10250_new#10284_alt#10370 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10250_new#10284_in_dense#10373 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#10228_prev#10262 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#10250_new#10284 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10231_stored#10381 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#10231_stored#10394 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#10263_alt#10353 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_reached#10250 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#10234 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10231 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#10263 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#10246 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#10226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10249 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#10248 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#10227 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#10263_use_dense#10358 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#10263_to_sparse#10368 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#10250_new#10284_alt#10370, ###D_reached#10250_new#10284_in_dense#10373, ##D_bucket#10228_prev#10262, ##D_reached#10250_new#10284, ##G_L#10231_stored#10381, ##G_L#10231_stored#10394, ##active#10263_alt#10353, ##active#10263_to_sparse#10368, ##active#10263_use_dense#10358, #D_reached#10250, #G_H#10234, #G_L#10231, #active#10263, #bucket#10246, #delta#10226, #hi#10249, #lo#10248, #start#10227, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_9808a25e24ed45508bfc346c5e4f80cb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v21[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v22 .= false
        v22[] <<Finch.initwrite(false)>>= !(v21[])
        return v4,v5,v6,v7,v8,v9,v10,v22,v21,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20
    end
end)

# block kernel 58
# arguments: #active#10263 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10250_new#10284_alt#10370 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10250_new#10284_in_dense#10373 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#10228_prev#10262 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#10250_new#10284 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10231_stored#10381 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#10231_stored#10394 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#10263_use_dense#10358 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_reached#10250 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#10234 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10231 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#10246 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#10226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10249 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#10248 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#10227 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#10263_alt#10353 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#10250_new#10284_alt#10370, ###D_reached#10250_new#10284_in_dense#10373, ##D_bucket#10228_prev#10262, ##D_reached#10250_new#10284, ##G_L#10231_stored#10381, ##G_L#10231_stored#10394, ##active#10263_alt#10353, ##active#10263_use_dense#10358, #D_reached#10250, #G_H#10234, #G_L#10231, #active#10263, #bucket#10246, #delta#10226, #hi#10249, #lo#10248, #start#10227, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_92db5805dfb24bd095784f176e2c3bb7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v17 .= Inf
        for v36 = 1:v18
            for v37 = 1:v19
                let v38 = v0[v37,v36]
                    if !isequal(v38,Inf)
                        v17[v37,v36] <<Finch.initwrite(Inf)>>= v38
                    end
                end
            end
        end
        return v1,v2,v3,v4,v5,v6,v17,v7,v8,v9,v10,v0,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 59
# arguments: ##D_reached#10250_new#10284 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#10228_prev#10262 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#10248 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10249 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#10250_new#10284_alt#10370 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10250_new#10284_in_dense#10373 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_L#10231_stored#10381 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#10231_stored#10394 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#10263_use_dense#10358 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_reached#10250 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#10234 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10231 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#10263 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#10246 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#10226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#10227 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##active#10263_alt#10353 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##lo#10248_local#13596 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#10249_local#13599 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ###D_reached#10250_new#10284_alt#10370, ###D_reached#10250_new#10284_in_dense#10373, ##D_bucket#10228_prev#10262, ##D_reached#10250_new#10284, ##G_L#10231_stored#10381, ##G_L#10231_stored#10394, ##active#10263_alt#10353, ##active#10263_use_dense#10358, #D_reached#10250, #G_H#10234, #G_L#10231, #active#10263, #bucket#10246, #delta#10226, #hi#10249, #lo#10248, #start#10227, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Scalar{0.0, Float64}(0.0)
        v19 = Finch.Scalar{0.0, Float64}(0.0)
        v20 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_b102a02fa29446639a0361b638589a19(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v18 .= 0.0
        v18[] := v3[]
        v19 .= 0.0
        v19[] := v4[]
        v17 .= Inf
        for v38 = 1:v20
            for v39 = 1:v21
                let v40 = v2[v39,v38]
                    let v41 = v1[v39,v38]
                        let v42 = v0[v39,v38]
                            if !isequal(ifelse(Finch.and(!isequal(v42,Inf),!isequal(v41,ifelse(Finch.and((v40 >= v18[]),(v40 < v19[])),v40,Inf))),ifelse(Finch.and((v40 >= v18[]),(v40 < v19[])),v40,Inf),Inf),Inf)
                                v17[v39,v38] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v42,Inf),!isequal(v41,ifelse(Finch.and((v40 >= v18[]),(v40 < v19[])),v40,Inf))),ifelse(Finch.and((v40 >= v18[]),(v40 < v19[])),v40,Inf),Inf)
                            end
                        end
                    end
                end
            end
        end
        return v5,v6,v1,v0,v7,v8,v17,v9,v10,v11,v12,v13,v14,v15,v4,v3,v16,v2
    end
end)

# block kernel 60
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10250_new#10284_alt#10370 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10250_new#10284_in_dense#10373 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#10228_prev#10262 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#10250_new#10284 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10231_stored#10381 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#10231_stored#10394 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#10263_alt#10353 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_reached#10250 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#10234 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10231 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#10263 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#10246 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#10226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10249 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#10248 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#10227 :: FiberTensorFType(ElementLevelFType(fv=inf))
# produces: ###D_reached#10250_new#10284_alt#10370, ###D_reached#10250_new#10284_in_dense#10373, ##D_bucket#10228_prev#10262, ##D_reached#10250_new#10284, ##G_L#10231_stored#10381, ##G_L#10231_stored#10394, ##active#10263_alt#10353, #D_reached#10250, #G_H#10234, #G_L#10231, #active#10263, #bucket#10246, #delta#10226, #hi#10249, #lo#10248, #start#10227, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_6b3aae91a8b941c7b6aa570bb1bf47a8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        for v35 = 1:v17
            for v36 = 1:v18
                v0[v36,v35] <<min>>= v1[v36,v35]
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v0
    end
end)

# block kernel 61
# arguments: ###D_reached#10250_new#10284_stored#10361 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#10250_new#10284_stored#10362 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#10263_size#10359 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#10263_size#10360 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#10250_new#10284_alt#10370 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10250_new#10284_in_dense#10373 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#10228_prev#10262 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#10250_new#10284 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10231_stored#10381 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#10231_stored#10394 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#10263_alt#10353 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_reached#10250 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#10234 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10231 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#10263 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#10246 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#10226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10249 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#10248 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#10227 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#10263_est#10363 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#10263_use_dense#10358 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#10250_new#10284_alt#10370, ###D_reached#10250_new#10284_in_dense#10373, ##D_bucket#10228_prev#10262, ##D_reached#10250_new#10284, ##G_L#10231_stored#10381, ##G_L#10231_stored#10394, ##active#10263_alt#10353, ##active#10263_use_dense#10358, #D_reached#10250, #G_H#10234, #G_L#10231, #active#10263, #bucket#10246, #delta#10226, #hi#10249, #lo#10248, #start#10227, D
# reuses kernel_1db28e612ab040bca4def295241b55b9

# block kernel 62
# arguments: ###D_reached#10250_new#10284_alt#10370 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#10228_prev#10262 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#10248 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10249 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#10250_new#10284_in_dense#10373 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#10250_new#10284 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10231_stored#10381 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#10231_stored#10394 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#10263_alt#10353 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_reached#10250 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#10234 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10231 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#10246 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#10226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#10227 :: FiberTensorFType(ElementLevelFType(fv=inf)), #active#10263 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#10263_nnz_count#10357 :: FiberTensorFType(ElementLevelFType(fv=0)), ##lo#10248_local#13842 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#10249_local#13845 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ###active#10263_nnz_count#10357_local#13848 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ###D_reached#10250_new#10284_alt#10370, ###D_reached#10250_new#10284_in_dense#10373, ##D_bucket#10228_prev#10262, ##D_reached#10250_new#10284, ##G_L#10231_stored#10381, ##G_L#10231_stored#10394, ##active#10263_alt#10353, #D_reached#10250, #G_H#10234, #G_L#10231, #active#10263, #bucket#10246, #delta#10226, #hi#10249, #lo#10248, #start#10227, D, ##active#10263_nnz_count#10357
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Scalar{0.0, Float64}(0.0)
        v19 = Finch.Scalar{0.0, Float64}(0.0)
        v20 = Finch.Scalar{0, Int64}(0)
        v21 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_0a5035299e4b45f086e2023e05082013(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v18 .= 0.0
        v18[] := v3[]
        v19 .= 0.0
        v19[] := v4[]
        v16 .= Inf
        v20 .= 0
        for v39 = 1:v21
            for v40 = 1:v22
                let v41 = v2[v40,v39]
                    let v42 = v1[v40,v39]
                        let v43 = v0[v40,v39]
                            v16[v40,v39] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v43,Inf),!isequal(v42,ifelse(Finch.and((v41 >= v18[]),(v41 < v19[])),v41,Inf))),ifelse(Finch.and((v41 >= v18[]),(v41 < v19[])),v41,Inf),Inf)
                            v20[] += !isequal(ifelse(Finch.and(!isequal(v43,Inf),!isequal(v42,ifelse(Finch.and((v41 >= v18[]),(v41 < v19[])),v41,Inf))),ifelse(Finch.and((v41 >= v18[]),(v41 < v19[])),v41,Inf),Inf),Inf)
                        end
                    end
                end
            end
        end
        v17 .= 0
        v17[] := v20[]
        return v0,v5,v1,v6,v7,v8,v9,v10,v11,v12,v16,v13,v14,v4,v3,v15,v2,v17
    end
end)

# block kernel 63
# arguments: ##active#10263_stored#10364 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#10263_stored#10365 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#10263_size#10366 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#10263_size#10367 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#10250_new#10284_alt#10370 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10250_new#10284_in_dense#10373 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#10228_prev#10262 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#10250_new#10284 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10231_stored#10381 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#10231_stored#10394 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#10263_alt#10353 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_reached#10250 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#10234 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10231 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#10263 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#10246 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#10226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10249 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#10248 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#10227 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#10263_use_dense#10358 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#10263_to_sparse#10368 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#10250_new#10284_alt#10370, ###D_reached#10250_new#10284_in_dense#10373, ##D_bucket#10228_prev#10262, ##D_reached#10250_new#10284, ##G_L#10231_stored#10381, ##G_L#10231_stored#10394, ##active#10263_alt#10353, ##active#10263_to_sparse#10368, ##active#10263_use_dense#10358, #D_reached#10250, #G_H#10234, #G_L#10231, #active#10263, #bucket#10246, #delta#10226, #hi#10249, #lo#10248, #start#10227, D
# reuses kernel_9808a25e24ed45508bfc346c5e4f80cb

# block kernel 64
# arguments: #active#10263 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10250_new#10284_alt#10370 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10250_new#10284_in_dense#10373 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#10228_prev#10262 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#10250_new#10284 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10231_stored#10381 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#10231_stored#10394 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#10263_use_dense#10358 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_reached#10250 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#10234 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10231 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#10246 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#10226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10249 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#10248 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#10227 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#10263_alt#10353 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#10250_new#10284_alt#10370, ###D_reached#10250_new#10284_in_dense#10373, ##D_bucket#10228_prev#10262, ##D_reached#10250_new#10284, ##G_L#10231_stored#10381, ##G_L#10231_stored#10394, ##active#10263_alt#10353, ##active#10263_use_dense#10358, #D_reached#10250, #G_H#10234, #G_L#10231, #active#10263, #bucket#10246, #delta#10226, #hi#10249, #lo#10248, #start#10227, D
# reuses kernel_92db5805dfb24bd095784f176e2c3bb7

# block kernel 65
# arguments: ###D_reached#10250_new#10284_alt#10370 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#10228_prev#10262 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#10248 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10249 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#10250_new#10284_in_dense#10373 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#10250_new#10284 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10231_stored#10381 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#10231_stored#10394 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#10263_use_dense#10358 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_reached#10250 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#10234 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10231 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#10263 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#10246 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#10226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#10227 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##active#10263_alt#10353 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##lo#10248_local#13907 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#10249_local#13910 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ###D_reached#10250_new#10284_alt#10370, ###D_reached#10250_new#10284_in_dense#10373, ##D_bucket#10228_prev#10262, ##D_reached#10250_new#10284, ##G_L#10231_stored#10381, ##G_L#10231_stored#10394, ##active#10263_alt#10353, ##active#10263_use_dense#10358, #D_reached#10250, #G_H#10234, #G_L#10231, #active#10263, #bucket#10246, #delta#10226, #hi#10249, #lo#10248, #start#10227, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Scalar{0.0, Float64}(0.0)
        v19 = Finch.Scalar{0.0, Float64}(0.0)
        v20 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_82d1fb0092e446579e5a4f2fa43bd5ef(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v18 .= 0.0
        v18[] := v3[]
        v19 .= 0.0
        v19[] := v4[]
        v17 .= Inf
        for v38 = 1:v20
            for v39 = 1:v21
                let v40 = v2[v39,v38]
                    let v41 = v1[v39,v38]
                        let v42 = v0[v39,v38]
                            if !isequal(ifelse(Finch.and(!isequal(v42,Inf),!isequal(v41,ifelse(Finch.and((v40 >= v18[]),(v40 < v19[])),v40,Inf))),ifelse(Finch.and((v40 >= v18[]),(v40 < v19[])),v40,Inf),Inf),Inf)
                                v17[v39,v38] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v42,Inf),!isequal(v41,ifelse(Finch.and((v40 >= v18[]),(v40 < v19[])),v40,Inf))),ifelse(Finch.and((v40 >= v18[]),(v40 < v19[])),v40,Inf),Inf)
                            end
                        end
                    end
                end
            end
        end
        return v0,v5,v1,v6,v7,v8,v17,v9,v10,v11,v12,v13,v14,v15,v4,v3,v16,v2
    end
end)

# block kernel 66
# arguments: ##active#10263_use_dense#10358 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#10250_new#10284_alt#10370 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10250_new#10284_in_dense#10373 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#10228_prev#10262 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#10250_new#10284 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10231_stored#10381 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#10231_stored#10394 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#10263_alt#10353 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_reached#10250 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#10234 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10231 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#10263 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#10246 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#10226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10249 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#10248 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#10227 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#10263_in_dense#10356 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#10250_new#10284_alt#10370, ###D_reached#10250_new#10284_in_dense#10373, ##D_bucket#10228_prev#10262, ##D_reached#10250_new#10284, ##G_L#10231_stored#10381, ##G_L#10231_stored#10394, ##active#10263_alt#10353, ##active#10263_in_dense#10356, ##active#10263_use_dense#10358, #D_reached#10250, #G_H#10234, #G_L#10231, #active#10263, #bucket#10246, #delta#10226, #hi#10249, #lo#10248, #start#10227, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_d69aad79aa7a497090e5252b99a693b8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v18,v0,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17
    end
end)

# block kernel 67
# arguments: #active#10263 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#10248 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10249 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#10228_prev#10262 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10250_new#10284_alt#10370 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10250_new#10284_in_dense#10373 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#10250_new#10284 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10231_stored#10381 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#10231_stored#10394 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#10263_alt#10353 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#10263_in_dense#10356 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_reached#10250 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#10234 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10231 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#10246 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#10226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#10227 :: FiberTensorFType(ElementLevelFType(fv=inf)), #changed#10285 :: FiberTensorFType(ElementLevelFType(fv=False)), ##lo#10248_local#14093 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#10249_local#14096 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##changed#10285_local#14099 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ###D_reached#10250_new#10284_alt#10370, ###D_reached#10250_new#10284_in_dense#10373, ##D_bucket#10228_prev#10262, ##D_reached#10250_new#10284, ##G_L#10231_stored#10381, ##G_L#10231_stored#10394, ##active#10263_alt#10353, ##active#10263_in_dense#10356, #D_reached#10250, #G_H#10234, #G_L#10231, #active#10263, #bucket#10246, #changed#10285, #delta#10226, #hi#10249, #lo#10248, #start#10227, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = Finch.Scalar{0.0, Float64}(0.0)
        v20 = Finch.Scalar{0.0, Float64}(0.0)
        v21 = Finch.Scalar{false, Bool}(false)
        v22 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_08080e07a14a460fb622d4d101a84c92(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v19 .= 0.0
        v19[] := v2[]
        v20 .= 0.0
        v20[] := v3[]
        v21 .= false
        for v40 = 1:v22
            for v41 = 1:v23
                let v42 = v1[v41,v40]
                    let v43 = v0[v41,v40]
                        if !isequal(v43,Inf)
                            v4[v41,v40] := ifelse(Finch.and((v42 >= v19[]),(v42 < v20[])),v42,Inf)
                        end
                        v21[] |= !isequal(v43,Inf)
                    end
                end
            end
        end
        v18 .= false
        v18[] := v21[]
        return v5,v6,v4,v7,v8,v9,v10,v11,v12,v13,v14,v0,v15,v18,v16,v3,v2,v17,v1
    end
end)

# block kernel 68
# arguments: ##active#10263_alt#10353 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#10248 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10249 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#10228_prev#10262 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10250_new#10284_alt#10370 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10250_new#10284_in_dense#10373 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#10250_new#10284 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10231_stored#10381 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#10231_stored#10394 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#10263_in_dense#10356 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_reached#10250 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#10234 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10231 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#10263 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#10246 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#10226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#10227 :: FiberTensorFType(ElementLevelFType(fv=inf)), #changed#10285 :: FiberTensorFType(ElementLevelFType(fv=False)), ##lo#10248_local#14162 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#10249_local#14165 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##changed#10285_local#14168 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ###D_reached#10250_new#10284_alt#10370, ###D_reached#10250_new#10284_in_dense#10373, ##D_bucket#10228_prev#10262, ##D_reached#10250_new#10284, ##G_L#10231_stored#10381, ##G_L#10231_stored#10394, ##active#10263_alt#10353, ##active#10263_in_dense#10356, #D_reached#10250, #G_H#10234, #G_L#10231, #active#10263, #bucket#10246, #changed#10285, #delta#10226, #hi#10249, #lo#10248, #start#10227, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = Finch.Scalar{0.0, Float64}(0.0)
        v20 = Finch.Scalar{0.0, Float64}(0.0)
        v21 = Finch.Scalar{false, Bool}(false)
        v22 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_6cf9a828f3c746a2ad826ca402bde4bb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v19 .= 0.0
        v19[] := v2[]
        v20 .= 0.0
        v20[] := v3[]
        v21 .= false
        for v40 = 1:v22
            for v41 = 1:v23
                let v42 = v1[v41,v40]
                    let v43 = v0[v41,v40]
                        if !isequal(v43,Inf)
                            v4[v41,v40] := ifelse(Finch.and((v42 >= v19[]),(v42 < v20[])),v42,Inf)
                        end
                        v21[] |= !isequal(v43,Inf)
                    end
                end
            end
        end
        v18 .= false
        v18[] := v21[]
        return v5,v6,v4,v7,v8,v9,v0,v10,v11,v12,v13,v14,v15,v18,v16,v3,v2,v17,v1
    end
end)

# block kernel 69
# arguments: ##active#10263_in_dense#10356 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#10250_new#10284_in_dense#10373 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_reached#10250 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#10234 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10231 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#10246 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#10226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10249 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#10248 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#10227 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#10263_in_alt#10369 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#10250_new#10284_in_dense#10373, ##active#10263_in_alt#10369, #D_reached#10250, #G_H#10234, #G_L#10231, #bucket#10246, #delta#10226, #hi#10249, #lo#10248, #start#10227, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_4bcc80542706408b8729b4f59a4b3885(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v11,v2,v3,v4,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 70
# arguments: ###D_reached#10250_new#10284_in_dense#10373 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_reached#10250 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#10234 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10231 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#10246 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#10226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10249 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#10248 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#10227 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10250_new#10284_in_alt#10401 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#10250_new#10284_in_alt#10401, #D_reached#10250, #G_H#10234, #G_L#10231, #bucket#10246, #delta#10226, #hi#10249, #lo#10248, #start#10227, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_cbddbfe8446b402799fba14dc1c9db85(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10 .= false
        v10[] <<Finch.initwrite(false)>>= !(v0[])
        return v10,v1,v2,v3,v4,v5,v6,v7,v8,v9
    end
end)

# block kernel 71
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#10248 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10249 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_reached#10250 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#10234 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10231 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#10246 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#10226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#10227 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket#10228 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##lo#10248_local#14233 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#10249_local#14236 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: #D_bucket#10228, #D_reached#10250, #G_H#10234, #G_L#10231, #bucket#10246, #delta#10226, #start#10227, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_5e62d54d2843408da1cbfc3f88dfdc0a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v10 .= 0.0
        v10[] := v1[]
        v11 .= 0.0
        v11[] := v2[]
        v9 .= Inf
        for v22 = 1:v12
            for v23 = 1:v13
                let v24 = v0[v23,v22]
                    v9[v23,v22] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v24 >= v10[]),(v24 < v11[])),v24,Inf)
                end
            end
        end
        return v9,v3,v4,v5,v6,v7,v8,v0
    end
end)

# block kernel 72
# arguments: #D_bucket#10228 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#10250 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#10234 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10231 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#10246 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#10226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #init_arg#10292 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#10293 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#10227 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#10228_prev#10264 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#10228_prev#10264, #D_bucket#10228, #D_reached#10250, #G_H#10234, #G_L#10231, #bucket#10246, #delta#10226, #init_arg#10292, #init_arg#10293, #start#10227, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_acc8a171ed094d8b8fc0bf5453cdeaf1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v10 .= Inf
        for v23 = 1:v11
            for v24 = 1:v12
                v10[v24,v23] <<Finch.initwrite(Inf)>>= v0[v24,v23]
            end
        end
        return v10,v0,v1,v2,v3,v4,v5,v6,v7,v8,v9
    end
end)

# block kernel 73
# arguments: #D_bucket#10228 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#10234 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#10246 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#10227 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#10226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#10228_prev#10264 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#10250 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_L#10231 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#10265 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #init_arg#10292 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#10293 :: FiberTensorFType(ElementLevelFType(fv=0)), #D_reached_heavy#10253 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #remaining#10247 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#10256 :: FiberTensorFType(ElementLevelFType(fv=False)), ##bucket#10246_local#14328 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64), ##start#10227_local#14331 :: LocalScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64), ##delta#10226_local#14334 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##remaining#10247_local#14337 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##D_bucket#10228_prev#10264, #D_reached#10250, #G_H#10234, #G_L#10231, #active#10265, #bucket#10246, #condition#10256, #delta#10226, #init_arg#10292, #init_arg#10293, #start#10227, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = Finch.Scalar{Inf, Float64}(Inf)
        v17 = Finch.Scalar{0.0, Float64}(0.0)
        v18 = Finch.Scalar{0, Int64}(0)
        v19 = 1
        v20 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_c95a4ad28bb54c56851e9d4e39bf79fb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v22)
        v15 .= 0
        v15[] := v3[]
        v16 .= Inf
        v16[] := v4[]
        v17 .= 0.0
        v17[] := v5[]
        v12 .= Inf
        for v35 = 1:v19
            for v36 = 1:v20
                let v37 = v0[v36,v35]
                    if !isequal(v37,Inf)
                        for v38 = 1:v22
                            let v39 = v1[v38,v36]
                                if !isequal((v37 + v39),Inf)
                                    v12[v38,v35] <<min>>= (v37 + v39)
                                end
                            end
                        end
                    end
                end
            end
        end
        for v40 = 1:v19
            for v41 = 1:v22
                v2[v41,v40] <<min>>= v12[v41,v40]
            end
        end
        v15[] += 1
        v18 .= 0
        for v42 = 1:v19
            for v43 = 1:v22
                let v44 = v2[v43,v42]
                    v18[] += Finch.and((v44 >= (v16[] + (v15[] * v17[]))),!isequal(v44,Inf))
                end
            end
        end
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= (v18[] > 0)
        v3 .= 0
        v3[] := v15[]
        return v6,v7,v1,v8,v9,v3,v14,v5,v10,v11,v4,v2
    end
end)

# block kernel 74
# arguments: ##D_bucket#10228_prev#10264 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#10250_new#10276 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#10265_alt#10450 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#10234 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10231 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#10263 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#10265 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#10246 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#10256 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#10226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#10227 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#10265_in_dense#10453 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#10228_prev#10264, ##D_reached#10250_new#10276, ##active#10265_alt#10450, ##active#10265_in_dense#10453, #G_H#10234, #G_L#10231, #active#10263, #active#10265, #bucket#10246, #condition#10256, #delta#10226, #start#10227, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_86465c8422254b3bab5c9b7000091e98(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12[] := true
        return v0,v1,v2,v12,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 75
# arguments: #start#10227 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#10246 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#10226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10250_new#10276_alt#10418 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#10228_prev#10264 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#10250_new#10276 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10231_stored#10429 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#10231_stored#10442 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#10263_alt#10402 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#10265_alt#10450 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#10234 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10231 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#10265 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#10248 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10249 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#10263 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#10228_prev#10262 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #changed#10277 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#10263_in_dense#10405 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#10250_new#10276_in_dense#10421 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#10263_nnz_count#10357 :: FiberTensorFType(ElementLevelFType(fv=0)), ##lo#10248_local#14452 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#10249_local#14455 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ###active#10263_nnz_count#10357_local#14458 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ###D_reached#10250_new#10276_alt#10418, ###D_reached#10250_new#10276_in_dense#10421, ##D_bucket#10228_prev#10262, ##D_bucket#10228_prev#10264, ##D_reached#10250_new#10276, ##G_L#10231_stored#10429, ##G_L#10231_stored#10442, ##active#10263_alt#10402, ##active#10263_in_dense#10405, ##active#10265_alt#10450, #G_H#10234, #G_L#10231, #active#10263, #active#10265, #bucket#10246, #changed#10277, #delta#10226, #hi#10249, #lo#10248, #start#10227, D, ##active#10263_nnz_count#10357
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v20 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v22 = Finch.Scalar{0.0, Float64}(0.0)
        v23 = Finch.Scalar{0.0, Float64}(0.0)
        v24 = Finch.Scalar{0, Int64}(0)
        v25 = 1
        v26 = 1
    Finch.@finch_kernel function kernel_47c285be9fd44c379f812376af60d975(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26)
        v22 .= 0.0
        v22[] := v14[]
        v23 .= 0.0
        v23[] := v15[]
        v22[] := (v0[] + (v1[] * v2[]))
        v23[] := (v0[] + ((v1[] + 1) * v2[]))
        v16 .= Inf
        v24 .= 0
        v17 .= Inf
        for v47 = 1:v25
            for v48 = 1:v26
                let v49 = v3[v48,v47]
                    v16[v48,v47] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v49 >= v22[]),(v49 < v23[])),v49,Inf)
                    v24[] += !isequal(ifelse(Finch.and((v49 >= v22[]),(v49 < v23[])),v49,Inf),Inf)
                    v17[v48,v47] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v49 >= v22[]),(v49 < v23[])),v49,Inf)
                end
            end
        end
        v18[] := true
        v19[] := true
        v20[] := true
        v14 .= 0.0
        v14[] := v22[]
        v15 .= 0.0
        v15[] := v23[]
        v21 .= 0
        v21[] := v24[]
        return v4,v20,v17,v5,v6,v7,v8,v9,v19,v10,v11,v12,v16,v13,v1,v18,v2,v15,v14,v0,v3,v21
    end
end)

# block kernel 76
# arguments: ##active#10263_stored#10426 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#10263_stored#10427 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#10231_size#10428 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_L#10231_stored#10429 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#10250_new#10276_size#10424 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#10250_new#10276_size#10425 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#10250_new#10276_alt#10418 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#10228_prev#10262 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#10228_prev#10264 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#10250_new#10276 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10231_stored#10442 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#10263_alt#10402 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#10265_alt#10450 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#10234 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10231 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#10263 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#10265 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#10246 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#10226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10249 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#10248 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#10227 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10250_new#10276_est#10430 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#10250_new#10276_use_dense#10423 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#10250_new#10276_alt#10418, ###D_reached#10250_new#10276_use_dense#10423, ##D_bucket#10228_prev#10262, ##D_bucket#10228_prev#10264, ##D_reached#10250_new#10276, ##G_L#10231_stored#10429, ##G_L#10231_stored#10442, ##active#10263_alt#10402, ##active#10265_alt#10450, #G_H#10234, #G_L#10231, #active#10263, #active#10265, #bucket#10246, #delta#10226, #hi#10249, #lo#10248, #start#10227, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_f56b61e7587144489d12f920384fccf3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v23[] := min(((max(v0[],1) * max(min(v1[],v2[]),1)) * max(v3[],1)),(v4[] * v5[]))
        v24[] := (v23[] > (0.04 * (v4[] * v5[])))
        return v6,v24,v7,v8,v9,v3,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22
    end
end)

# block kernel 77
# arguments: #active#10263 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#10231 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10250_new#10276_alt#10418 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#10228_prev#10262 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#10228_prev#10264 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10231_stored#10429 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#10231_stored#10442 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#10263_alt#10402 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#10265_alt#10450 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#10234 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#10265 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#10246 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#10226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10249 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#10248 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#10227 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#10250_new#10276 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10250_new#10276_nnz_count#10422 :: FiberTensorFType(ElementLevelFType(fv=0)), ####D_reached#10250_new#10276_nnz_count#10422_local#14662 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ###D_reached#10250_new#10276_alt#10418, ##D_bucket#10228_prev#10262, ##D_bucket#10228_prev#10264, ##D_reached#10250_new#10276, ##G_L#10231_stored#10429, ##G_L#10231_stored#10442, ##active#10263_alt#10402, ##active#10265_alt#10450, #G_H#10234, #G_L#10231, #active#10263, #active#10265, #bucket#10246, #delta#10226, #hi#10249, #lo#10248, #start#10227, D, ###D_reached#10250_new#10276_nnz_count#10422
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Scalar{0, Int64}(0)
        v20 = 1
        v21 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_530bff9d00a54942b1bee84fc1b9dcfb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v23)
        v17 .= Inf
        for v42 = 1:v20
            for v43 = 1:v21
                let v44 = v0[v43,v42]
                    if !isequal(v44,Inf)
                        for v45 = 1:v23
                            v17[v45,v42] <<min>>= (v44 + v1[v45,v43])
                        end
                    end
                end
            end
        end
        v19 .= 0
        for v46 = 1:v20
            for v47 = 1:v23
                v19[] += !isequal(v17[v47,v46],Inf)
            end
        end
        v18 .= 0
        v18[] := v19[]
        return v2,v3,v4,v17,v5,v6,v7,v8,v9,v1,v0,v10,v11,v12,v13,v14,v15,v16,v18
    end
end)

# block kernel 78
# arguments: ###D_reached#10250_new#10276_stored#10431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#10250_new#10276_stored#10432 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#10250_new#10276_size#10433 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#10250_new#10276_size#10434 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#10250_new#10276_alt#10418 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#10228_prev#10262 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#10228_prev#10264 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#10250_new#10276 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10231_stored#10429 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#10231_stored#10442 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#10263_alt#10402 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#10265_alt#10450 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#10234 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10231 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#10263 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#10265 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#10246 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#10226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10249 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#10248 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#10227 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10250_new#10276_use_dense#10423 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#10250_new#10276_to_sparse#10435 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#10250_new#10276_alt#10418, ###D_reached#10250_new#10276_to_sparse#10435, ###D_reached#10250_new#10276_use_dense#10423, ##D_bucket#10228_prev#10262, ##D_bucket#10228_prev#10264, ##D_reached#10250_new#10276, ##G_L#10231_stored#10429, ##G_L#10231_stored#10442, ##active#10263_alt#10402, ##active#10265_alt#10450, #G_H#10234, #G_L#10231, #active#10263, #active#10265, #bucket#10246, #delta#10226, #hi#10249, #lo#10248, #start#10227, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v23 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_a1d325ddbe7943b58e6d0024f785e755(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v22[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v23 .= false
        v23[] <<Finch.initwrite(false)>>= !(v22[])
        return v4,v23,v22,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21
    end
end)

# block kernel 79
# arguments: ##D_reached#10250_new#10276 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10250_new#10276_use_dense#10423 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#10228_prev#10262 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#10228_prev#10264 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10231_stored#10429 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#10231_stored#10442 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#10263_alt#10402 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#10265_alt#10450 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#10234 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10231 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#10263 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#10265 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#10246 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#10226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10249 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#10248 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#10227 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10250_new#10276_alt#10418 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#10250_new#10276_alt#10418, ###D_reached#10250_new#10276_use_dense#10423, ##D_bucket#10228_prev#10262, ##D_bucket#10228_prev#10264, ##D_reached#10250_new#10276, ##G_L#10231_stored#10429, ##G_L#10231_stored#10442, ##active#10263_alt#10402, ##active#10265_alt#10450, #G_H#10234, #G_L#10231, #active#10263, #active#10265, #bucket#10246, #delta#10226, #hi#10249, #lo#10248, #start#10227, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_66ce5ad0585e460ea00a1aa7290b40da(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v18 .= Inf
        for v41 = 1:v19
            for v42 = 1:v20
                let v43 = v0[v42,v41]
                    if !isequal(v43,Inf)
                        v18[v42,v41] <<Finch.initwrite(Inf)>>= v43
                    end
                end
            end
        end
        return v18,v1,v2,v3,v0,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17
    end
end)

# block kernel 80
# arguments: #active#10263 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#10231 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10250_new#10276_use_dense#10423 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#10228_prev#10262 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#10228_prev#10264 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#10250_new#10276 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10231_stored#10429 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#10231_stored#10442 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#10263_alt#10402 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#10265_alt#10450 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#10234 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#10265 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#10246 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#10226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10249 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#10248 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#10227 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10250_new#10276_alt#10418 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#10250_new#10276_alt#10418, ###D_reached#10250_new#10276_use_dense#10423, ##D_bucket#10228_prev#10262, ##D_bucket#10228_prev#10264, ##D_reached#10250_new#10276, ##G_L#10231_stored#10429, ##G_L#10231_stored#10442, ##active#10263_alt#10402, ##active#10265_alt#10450, #G_H#10234, #G_L#10231, #active#10263, #active#10265, #bucket#10246, #delta#10226, #hi#10249, #lo#10248, #start#10227, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = 1
        v20 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_06a29afc30bf43d28e7d9999b1c7d269(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v22)
        v18 .= Inf
        for v41 = 1:v19
            for v42 = 1:v20
                let v43 = v0[v42,v41]
                    if !isequal(v43,Inf)
                        for v44 = 1:v22
                            let v45 = v1[v44,v42]
                                if !isequal((v43 + v45),Inf)
                                    v18[v44,v41] <<min>>= (v43 + v45)
                                end
                            end
                        end
                    end
                end
            end
        end
        return v18,v2,v3,v4,v5,v6,v7,v8,v9,v10,v1,v0,v11,v12,v13,v14,v15,v16,v17
    end
end)

# block kernel 81
# arguments: ###D_reached#10250_new#10276_use_dense#10423 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#10250_new#10276_alt#10418 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#10228_prev#10262 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#10228_prev#10264 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#10250_new#10276 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10231_stored#10429 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#10231_stored#10442 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#10263_alt#10402 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#10265_alt#10450 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#10234 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10231 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#10263 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#10265 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#10246 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#10226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10249 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#10248 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#10227 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10250_new#10276_in_dense#10421 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#10250_new#10276_alt#10418, ###D_reached#10250_new#10276_in_dense#10421, ##D_bucket#10228_prev#10262, ##D_bucket#10228_prev#10264, ##D_reached#10250_new#10276, ##G_L#10231_stored#10429, ##G_L#10231_stored#10442, ##active#10263_alt#10402, ##active#10265_alt#10450, #G_H#10234, #G_L#10231, #active#10263, #active#10265, #bucket#10246, #delta#10226, #hi#10249, #lo#10248, #start#10227, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_0929963a04aa4525b3d90336b5e3930d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v19 .= false
        v19[] <<Finch.initwrite(false)>>= v0[]
        return v1,v19,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18
    end
end)

# block kernel 82
# arguments: ###active#10263_alt#10402_size#10439 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#10263_alt#10402_stored#10440 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#10231_size#10441 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_L#10231_stored#10442 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#10250_new#10276_size#10437 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#10250_new#10276_size#10438 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#10250_new#10276_alt#10418 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#10228_prev#10262 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#10228_prev#10264 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#10250_new#10276 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10231_stored#10429 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#10263_alt#10402 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#10265_alt#10450 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#10234 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10231 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#10263 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#10265 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#10246 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#10226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10249 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#10248 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#10227 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10250_new#10276_est#10443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#10250_new#10276_use_dense#10436 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#10250_new#10276_alt#10418, ###D_reached#10250_new#10276_use_dense#10436, ##D_bucket#10228_prev#10262, ##D_bucket#10228_prev#10264, ##D_reached#10250_new#10276, ##G_L#10231_stored#10429, ##G_L#10231_stored#10442, ##active#10263_alt#10402, ##active#10265_alt#10450, #G_H#10234, #G_L#10231, #active#10263, #active#10265, #bucket#10246, #delta#10226, #hi#10249, #lo#10248, #start#10227, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_3c24c2e689c741ed85fe1cf73dc669a9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v23[] := min(((max(v0[],1) * max(min(v1[],v2[]),1)) * max(v3[],1)),(v4[] * v5[]))
        v24[] := (v23[] > (0.04 * (v4[] * v5[])))
        return v6,v24,v7,v8,v9,v10,v3,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22
    end
end)

# block kernel 83
# arguments: ##active#10263_alt#10402 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_L#10231 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10250_new#10276_alt#10418 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#10228_prev#10262 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#10228_prev#10264 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10231_stored#10429 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#10231_stored#10442 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#10265_alt#10450 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#10234 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#10263 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#10265 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#10246 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#10226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10249 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#10248 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#10227 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#10250_new#10276 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10250_new#10276_nnz_count#10422 :: FiberTensorFType(ElementLevelFType(fv=0)), ####D_reached#10250_new#10276_nnz_count#10422_local#15059 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ###D_reached#10250_new#10276_alt#10418, ##D_bucket#10228_prev#10262, ##D_bucket#10228_prev#10264, ##D_reached#10250_new#10276, ##G_L#10231_stored#10429, ##G_L#10231_stored#10442, ##active#10263_alt#10402, ##active#10265_alt#10450, #G_H#10234, #G_L#10231, #active#10263, #active#10265, #bucket#10246, #delta#10226, #hi#10249, #lo#10248, #start#10227, D, ###D_reached#10250_new#10276_nnz_count#10422
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Scalar{0, Int64}(0)
        v20 = 1
        v21 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_b5a03357dc9646f29563d45f3c71bf25(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v23)
        v17 .= Inf
        for v42 = 1:v20
            for v43 = 1:v21
                let v44 = v0[v43,v42]
                    if !isequal(v44,Inf)
                        for v45 = 1:v23
                            v17[v45,v42] <<min>>= (v44 + v1[v45,v43])
                        end
                    end
                end
            end
        end
        v19 .= 0
        for v46 = 1:v20
            for v47 = 1:v23
                v19[] += !isequal(v17[v47,v46],Inf)
            end
        end
        v18 .= 0
        v18[] := v19[]
        return v2,v3,v4,v17,v5,v6,v0,v7,v8,v1,v9,v10,v11,v12,v13,v14,v15,v16,v18
    end
end)

# block kernel 84
# arguments: ###D_reached#10250_new#10276_stored#10444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#10250_new#10276_stored#10445 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#10250_new#10276_size#10446 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#10250_new#10276_size#10447 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#10250_new#10276_alt#10418 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#10228_prev#10262 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#10228_prev#10264 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#10250_new#10276 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10231_stored#10429 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#10231_stored#10442 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#10263_alt#10402 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#10265_alt#10450 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#10234 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10231 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#10263 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#10265 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#10246 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#10226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10249 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#10248 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#10227 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10250_new#10276_use_dense#10436 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#10250_new#10276_to_sparse#10448 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#10250_new#10276_alt#10418, ###D_reached#10250_new#10276_to_sparse#10448, ###D_reached#10250_new#10276_use_dense#10436, ##D_bucket#10228_prev#10262, ##D_bucket#10228_prev#10264, ##D_reached#10250_new#10276, ##G_L#10231_stored#10429, ##G_L#10231_stored#10442, ##active#10263_alt#10402, ##active#10265_alt#10450, #G_H#10234, #G_L#10231, #active#10263, #active#10265, #bucket#10246, #delta#10226, #hi#10249, #lo#10248, #start#10227, D
# reuses kernel_a1d325ddbe7943b58e6d0024f785e755

# block kernel 85
# arguments: ##D_reached#10250_new#10276 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10250_new#10276_use_dense#10436 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#10228_prev#10262 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#10228_prev#10264 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10231_stored#10429 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#10231_stored#10442 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#10263_alt#10402 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#10265_alt#10450 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#10234 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10231 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#10263 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#10265 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#10246 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#10226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10249 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#10248 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#10227 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10250_new#10276_alt#10418 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#10250_new#10276_alt#10418, ###D_reached#10250_new#10276_use_dense#10436, ##D_bucket#10228_prev#10262, ##D_bucket#10228_prev#10264, ##D_reached#10250_new#10276, ##G_L#10231_stored#10429, ##G_L#10231_stored#10442, ##active#10263_alt#10402, ##active#10265_alt#10450, #G_H#10234, #G_L#10231, #active#10263, #active#10265, #bucket#10246, #delta#10226, #hi#10249, #lo#10248, #start#10227, D
# reuses kernel_66ce5ad0585e460ea00a1aa7290b40da

# block kernel 86
# arguments: ##active#10263_alt#10402 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_L#10231 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10250_new#10276_use_dense#10436 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#10228_prev#10262 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#10228_prev#10264 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#10250_new#10276 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10231_stored#10429 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#10231_stored#10442 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#10265_alt#10450 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#10234 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#10263 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#10265 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#10246 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#10226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10249 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#10248 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#10227 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10250_new#10276_alt#10418 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#10250_new#10276_alt#10418, ###D_reached#10250_new#10276_use_dense#10436, ##D_bucket#10228_prev#10262, ##D_bucket#10228_prev#10264, ##D_reached#10250_new#10276, ##G_L#10231_stored#10429, ##G_L#10231_stored#10442, ##active#10263_alt#10402, ##active#10265_alt#10450, #G_H#10234, #G_L#10231, #active#10263, #active#10265, #bucket#10246, #delta#10226, #hi#10249, #lo#10248, #start#10227, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = 1
        v20 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_ed441cf3ac294b60a16122f79268b1b6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v22)
        v18 .= Inf
        for v41 = 1:v19
            for v42 = 1:v20
                let v43 = v0[v42,v41]
                    if !isequal(v43,Inf)
                        for v44 = 1:v22
                            let v45 = v1[v44,v42]
                                if !isequal((v43 + v45),Inf)
                                    v18[v44,v41] <<min>>= (v43 + v45)
                                end
                            end
                        end
                    end
                end
            end
        end
        return v18,v2,v3,v4,v5,v6,v7,v0,v8,v9,v1,v10,v11,v12,v13,v14,v15,v16,v17
    end
end)

# block kernel 87
# arguments: ###D_reached#10250_new#10276_use_dense#10436 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#10250_new#10276_alt#10418 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#10228_prev#10262 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#10228_prev#10264 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#10250_new#10276 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10231_stored#10429 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#10231_stored#10442 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#10263_alt#10402 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#10265_alt#10450 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#10234 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10231 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#10263 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#10265 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#10246 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#10226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10249 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#10248 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#10227 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10250_new#10276_in_dense#10421 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#10250_new#10276_alt#10418, ###D_reached#10250_new#10276_in_dense#10421, ##D_bucket#10228_prev#10262, ##D_bucket#10228_prev#10264, ##D_reached#10250_new#10276, ##G_L#10231_stored#10429, ##G_L#10231_stored#10442, ##active#10263_alt#10402, ##active#10265_alt#10450, #G_H#10234, #G_L#10231, #active#10263, #active#10265, #bucket#10246, #delta#10226, #hi#10249, #lo#10248, #start#10227, D
# reuses kernel_0929963a04aa4525b3d90336b5e3930d

# block kernel 88
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#10250_new#10276 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10250_new#10276_alt#10418 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10250_new#10276_in_dense#10421 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#10228_prev#10262 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#10228_prev#10264 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10231_stored#10429 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#10231_stored#10442 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#10263_alt#10402 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#10265_alt#10450 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#10234 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10231 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#10263 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#10265 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#10246 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#10226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10249 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#10248 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#10227 :: FiberTensorFType(ElementLevelFType(fv=inf))
# produces: ###D_reached#10250_new#10276_alt#10418, ###D_reached#10250_new#10276_in_dense#10421, ##D_bucket#10228_prev#10262, ##D_bucket#10228_prev#10264, ##D_reached#10250_new#10276, ##G_L#10231_stored#10429, ##G_L#10231_stored#10442, ##active#10263_alt#10402, ##active#10265_alt#10450, #G_H#10234, #G_L#10231, #active#10263, #active#10265, #bucket#10246, #delta#10226, #hi#10249, #lo#10248, #start#10227, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v19 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_50f38320234c4e0991267a1e7696131a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        for v41 = 1:v19
            for v42 = 1:v20
                v0[v42,v41] <<min>>= v1[v42,v41]
            end
        end
        return v2,v3,v4,v5,v1,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v0
    end
end)

# block kernel 89
# arguments: ###D_reached#10250_new#10276_stored#10409 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#10250_new#10276_stored#10410 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#10263_size#10407 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#10263_size#10408 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#10250_new#10276_alt#10418 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10250_new#10276_in_dense#10421 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#10228_prev#10262 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#10228_prev#10264 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#10250_new#10276 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10231_stored#10429 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#10231_stored#10442 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#10263_alt#10402 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#10265_alt#10450 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#10234 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10231 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#10263 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#10265 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#10246 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#10226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10249 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#10248 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#10227 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#10263_est#10411 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#10263_use_dense#10406 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#10250_new#10276_alt#10418, ###D_reached#10250_new#10276_in_dense#10421, ##D_bucket#10228_prev#10262, ##D_bucket#10228_prev#10264, ##D_reached#10250_new#10276, ##G_L#10231_stored#10429, ##G_L#10231_stored#10442, ##active#10263_alt#10402, ##active#10263_use_dense#10406, ##active#10265_alt#10450, #G_H#10234, #G_L#10231, #active#10263, #active#10265, #bucket#10246, #delta#10226, #hi#10249, #lo#10248, #start#10227, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_4e42349c0fc74f838178f63421bbbad6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v23[] := min((v0[] * v1[]),(v2[] * v3[]))
        v24[] := (v23[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v6,v7,v8,v9,v10,v11,v24,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22
    end
end)

# block kernel 90
# arguments: ##D_reached#10250_new#10276 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#10228_prev#10262 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#10248 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10249 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#10250_new#10276_alt#10418 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10250_new#10276_in_dense#10421 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#10228_prev#10264 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10231_stored#10429 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#10231_stored#10442 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#10263_alt#10402 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#10265_alt#10450 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#10234 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10231 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#10265 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#10246 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#10226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#10227 :: FiberTensorFType(ElementLevelFType(fv=inf)), #active#10263 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#10263_nnz_count#10357 :: FiberTensorFType(ElementLevelFType(fv=0)), ##lo#10248_local#15643 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#10249_local#15646 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ###active#10263_nnz_count#10357_local#15649 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ###D_reached#10250_new#10276_alt#10418, ###D_reached#10250_new#10276_in_dense#10421, ##D_bucket#10228_prev#10262, ##D_bucket#10228_prev#10264, ##D_reached#10250_new#10276, ##G_L#10231_stored#10429, ##G_L#10231_stored#10442, ##active#10263_alt#10402, ##active#10265_alt#10450, #G_H#10234, #G_L#10231, #active#10263, #active#10265, #bucket#10246, #delta#10226, #hi#10249, #lo#10248, #start#10227, D, ##active#10263_nnz_count#10357
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Scalar{0.0, Float64}(0.0)
        v21 = Finch.Scalar{0.0, Float64}(0.0)
        v22 = Finch.Scalar{0, Int64}(0)
        v23 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_e87047bc3caf40a78909363a862f2238(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v20 .= 0.0
        v20[] := v3[]
        v21 .= 0.0
        v21[] := v4[]
        v18 .= Inf
        v22 .= 0
        for v45 = 1:v23
            for v46 = 1:v24
                let v47 = v2[v46,v45]
                    let v48 = v1[v46,v45]
                        let v49 = v0[v46,v45]
                            v18[v46,v45] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v49,Inf),!isequal(v48,ifelse(Finch.and((v47 >= v20[]),(v47 < v21[])),v47,Inf))),ifelse(Finch.and((v47 >= v20[]),(v47 < v21[])),v47,Inf),Inf)
                            v22[] += !isequal(ifelse(Finch.and(!isequal(v49,Inf),!isequal(v48,ifelse(Finch.and((v47 >= v20[]),(v47 < v21[])),v47,Inf))),ifelse(Finch.and((v47 >= v20[]),(v47 < v21[])),v47,Inf),Inf),Inf)
                        end
                    end
                end
            end
        end
        v19 .= 0
        v19[] := v22[]
        return v5,v6,v1,v7,v0,v8,v9,v10,v11,v12,v13,v18,v14,v15,v16,v4,v3,v17,v2,v19
    end
end)

# block kernel 91
# arguments: ##active#10263_stored#10412 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#10263_stored#10413 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#10263_size#10414 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#10263_size#10415 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#10250_new#10276_alt#10418 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10250_new#10276_in_dense#10421 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#10228_prev#10262 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#10228_prev#10264 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#10250_new#10276 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10231_stored#10429 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#10231_stored#10442 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#10263_alt#10402 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#10265_alt#10450 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#10234 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10231 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#10263 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#10265 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#10246 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#10226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10249 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#10248 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#10227 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#10263_use_dense#10406 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#10263_to_sparse#10416 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#10250_new#10276_alt#10418, ###D_reached#10250_new#10276_in_dense#10421, ##D_bucket#10228_prev#10262, ##D_bucket#10228_prev#10264, ##D_reached#10250_new#10276, ##G_L#10231_stored#10429, ##G_L#10231_stored#10442, ##active#10263_alt#10402, ##active#10263_to_sparse#10416, ##active#10263_use_dense#10406, ##active#10265_alt#10450, #G_H#10234, #G_L#10231, #active#10263, #active#10265, #bucket#10246, #delta#10226, #hi#10249, #lo#10248, #start#10227, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v23 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v24 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_1a2064f80ea34e62a064028a183f3f46(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v23[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v24 .= false
        v24[] <<Finch.initwrite(false)>>= !(v23[])
        return v4,v5,v6,v7,v8,v9,v10,v11,v24,v23,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22
    end
end)

# block kernel 92
# arguments: #active#10263 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10250_new#10276_alt#10418 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10250_new#10276_in_dense#10421 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#10228_prev#10262 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#10228_prev#10264 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#10250_new#10276 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10231_stored#10429 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#10231_stored#10442 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#10263_use_dense#10406 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#10265_alt#10450 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#10234 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10231 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#10265 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#10246 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#10226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10249 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#10248 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#10227 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#10263_alt#10402 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#10250_new#10276_alt#10418, ###D_reached#10250_new#10276_in_dense#10421, ##D_bucket#10228_prev#10262, ##D_bucket#10228_prev#10264, ##D_reached#10250_new#10276, ##G_L#10231_stored#10429, ##G_L#10231_stored#10442, ##active#10263_alt#10402, ##active#10263_use_dense#10406, ##active#10265_alt#10450, #G_H#10234, #G_L#10231, #active#10263, #active#10265, #bucket#10246, #delta#10226, #hi#10249, #lo#10248, #start#10227, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_1fac178248154d6ab2c32b637f3fe57d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v19 .= Inf
        for v42 = 1:v20
            for v43 = 1:v21
                let v44 = v0[v43,v42]
                    if !isequal(v44,Inf)
                        v19[v43,v42] <<Finch.initwrite(Inf)>>= v44
                    end
                end
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v19,v8,v9,v10,v11,v0,v12,v13,v14,v15,v16,v17,v18
    end
end)

# block kernel 93
# arguments: ##D_reached#10250_new#10276 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#10228_prev#10262 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#10248 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10249 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#10250_new#10276_alt#10418 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10250_new#10276_in_dense#10421 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#10228_prev#10264 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10231_stored#10429 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#10231_stored#10442 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#10263_use_dense#10406 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#10265_alt#10450 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#10234 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10231 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#10263 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#10265 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#10246 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#10226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#10227 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##active#10263_alt#10402 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##lo#10248_local#15716 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#10249_local#15719 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ###D_reached#10250_new#10276_alt#10418, ###D_reached#10250_new#10276_in_dense#10421, ##D_bucket#10228_prev#10262, ##D_bucket#10228_prev#10264, ##D_reached#10250_new#10276, ##G_L#10231_stored#10429, ##G_L#10231_stored#10442, ##active#10263_alt#10402, ##active#10263_use_dense#10406, ##active#10265_alt#10450, #G_H#10234, #G_L#10231, #active#10263, #active#10265, #bucket#10246, #delta#10226, #hi#10249, #lo#10248, #start#10227, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Scalar{0.0, Float64}(0.0)
        v21 = Finch.Scalar{0.0, Float64}(0.0)
        v22 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_31e5646cfaaa41b79a29ebba6fb19595(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v20 .= 0.0
        v20[] := v3[]
        v21 .= 0.0
        v21[] := v4[]
        v19 .= Inf
        for v44 = 1:v22
            for v45 = 1:v23
                let v46 = v2[v45,v44]
                    let v47 = v1[v45,v44]
                        let v48 = v0[v45,v44]
                            if !isequal(ifelse(Finch.and(!isequal(v48,Inf),!isequal(v47,ifelse(Finch.and((v46 >= v20[]),(v46 < v21[])),v46,Inf))),ifelse(Finch.and((v46 >= v20[]),(v46 < v21[])),v46,Inf),Inf),Inf)
                                v19[v45,v44] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v48,Inf),!isequal(v47,ifelse(Finch.and((v46 >= v20[]),(v46 < v21[])),v46,Inf))),ifelse(Finch.and((v46 >= v20[]),(v46 < v21[])),v46,Inf),Inf)
                            end
                        end
                    end
                end
            end
        end
        return v5,v6,v1,v7,v0,v8,v9,v19,v10,v11,v12,v13,v14,v15,v16,v17,v4,v3,v18,v2
    end
end)

# block kernel 94
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10250_new#10276_alt#10418 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10250_new#10276_in_dense#10421 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#10228_prev#10262 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#10228_prev#10264 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#10250_new#10276 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10231_stored#10429 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#10231_stored#10442 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#10263_alt#10402 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#10265_alt#10450 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#10234 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10231 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#10263 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#10265 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#10246 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#10226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10249 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#10248 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#10227 :: FiberTensorFType(ElementLevelFType(fv=inf))
# produces: ###D_reached#10250_new#10276_alt#10418, ###D_reached#10250_new#10276_in_dense#10421, ##D_bucket#10228_prev#10262, ##D_bucket#10228_prev#10264, ##D_reached#10250_new#10276, ##G_L#10231_stored#10429, ##G_L#10231_stored#10442, ##active#10263_alt#10402, ##active#10265_alt#10450, #G_H#10234, #G_L#10231, #active#10263, #active#10265, #bucket#10246, #delta#10226, #hi#10249, #lo#10248, #start#10227, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v19 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_2f57a6ef269c402d826203fcf04fe0fe(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        for v41 = 1:v19
            for v42 = 1:v20
                v0[v42,v41] <<min>>= v1[v42,v41]
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v0
    end
end)

# block kernel 95
# arguments: ###D_reached#10250_new#10276_stored#10409 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#10250_new#10276_stored#10410 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#10263_size#10407 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#10263_size#10408 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#10250_new#10276_alt#10418 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10250_new#10276_in_dense#10421 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#10228_prev#10262 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#10228_prev#10264 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#10250_new#10276 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10231_stored#10429 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#10231_stored#10442 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#10263_alt#10402 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#10265_alt#10450 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#10234 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10231 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#10263 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#10265 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#10246 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#10226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10249 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#10248 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#10227 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#10263_est#10411 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#10263_use_dense#10406 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#10250_new#10276_alt#10418, ###D_reached#10250_new#10276_in_dense#10421, ##D_bucket#10228_prev#10262, ##D_bucket#10228_prev#10264, ##D_reached#10250_new#10276, ##G_L#10231_stored#10429, ##G_L#10231_stored#10442, ##active#10263_alt#10402, ##active#10263_use_dense#10406, ##active#10265_alt#10450, #G_H#10234, #G_L#10231, #active#10263, #active#10265, #bucket#10246, #delta#10226, #hi#10249, #lo#10248, #start#10227, D
# reuses kernel_4e42349c0fc74f838178f63421bbbad6

# block kernel 96
# arguments: ###D_reached#10250_new#10276_alt#10418 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#10228_prev#10262 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#10248 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10249 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#10250_new#10276_in_dense#10421 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#10228_prev#10264 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#10250_new#10276 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10231_stored#10429 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#10231_stored#10442 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#10263_alt#10402 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#10265_alt#10450 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#10234 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10231 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#10265 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#10246 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#10226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#10227 :: FiberTensorFType(ElementLevelFType(fv=inf)), #active#10263 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#10263_nnz_count#10357 :: FiberTensorFType(ElementLevelFType(fv=0)), ##lo#10248_local#15994 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#10249_local#15997 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ###active#10263_nnz_count#10357_local#16000 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ###D_reached#10250_new#10276_alt#10418, ###D_reached#10250_new#10276_in_dense#10421, ##D_bucket#10228_prev#10262, ##D_bucket#10228_prev#10264, ##D_reached#10250_new#10276, ##G_L#10231_stored#10429, ##G_L#10231_stored#10442, ##active#10263_alt#10402, ##active#10265_alt#10450, #G_H#10234, #G_L#10231, #active#10263, #active#10265, #bucket#10246, #delta#10226, #hi#10249, #lo#10248, #start#10227, D, ##active#10263_nnz_count#10357
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Scalar{0.0, Float64}(0.0)
        v21 = Finch.Scalar{0.0, Float64}(0.0)
        v22 = Finch.Scalar{0, Int64}(0)
        v23 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_98ca4b1d70bf4ccb978628df1bda0c1e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v20 .= 0.0
        v20[] := v3[]
        v21 .= 0.0
        v21[] := v4[]
        v18 .= Inf
        v22 .= 0
        for v45 = 1:v23
            for v46 = 1:v24
                let v47 = v2[v46,v45]
                    let v48 = v1[v46,v45]
                        let v49 = v0[v46,v45]
                            v18[v46,v45] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v49,Inf),!isequal(v48,ifelse(Finch.and((v47 >= v20[]),(v47 < v21[])),v47,Inf))),ifelse(Finch.and((v47 >= v20[]),(v47 < v21[])),v47,Inf),Inf)
                            v22[] += !isequal(ifelse(Finch.and(!isequal(v49,Inf),!isequal(v48,ifelse(Finch.and((v47 >= v20[]),(v47 < v21[])),v47,Inf))),ifelse(Finch.and((v47 >= v20[]),(v47 < v21[])),v47,Inf),Inf),Inf)
                        end
                    end
                end
            end
        end
        v19 .= 0
        v19[] := v22[]
        return v0,v5,v1,v6,v7,v8,v9,v10,v11,v12,v13,v18,v14,v15,v16,v4,v3,v17,v2,v19
    end
end)

# block kernel 97
# arguments: ##active#10263_stored#10412 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#10263_stored#10413 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#10263_size#10414 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#10263_size#10415 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#10250_new#10276_alt#10418 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10250_new#10276_in_dense#10421 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#10228_prev#10262 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#10228_prev#10264 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#10250_new#10276 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10231_stored#10429 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#10231_stored#10442 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#10263_alt#10402 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#10265_alt#10450 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#10234 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10231 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#10263 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#10265 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#10246 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#10226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10249 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#10248 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#10227 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#10263_use_dense#10406 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#10263_to_sparse#10416 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#10250_new#10276_alt#10418, ###D_reached#10250_new#10276_in_dense#10421, ##D_bucket#10228_prev#10262, ##D_bucket#10228_prev#10264, ##D_reached#10250_new#10276, ##G_L#10231_stored#10429, ##G_L#10231_stored#10442, ##active#10263_alt#10402, ##active#10263_to_sparse#10416, ##active#10263_use_dense#10406, ##active#10265_alt#10450, #G_H#10234, #G_L#10231, #active#10263, #active#10265, #bucket#10246, #delta#10226, #hi#10249, #lo#10248, #start#10227, D
# reuses kernel_1a2064f80ea34e62a064028a183f3f46

# block kernel 98
# arguments: #active#10263 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10250_new#10276_alt#10418 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10250_new#10276_in_dense#10421 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#10228_prev#10262 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#10228_prev#10264 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#10250_new#10276 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10231_stored#10429 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#10231_stored#10442 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#10263_use_dense#10406 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#10265_alt#10450 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#10234 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10231 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#10265 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#10246 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#10226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10249 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#10248 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#10227 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#10263_alt#10402 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#10250_new#10276_alt#10418, ###D_reached#10250_new#10276_in_dense#10421, ##D_bucket#10228_prev#10262, ##D_bucket#10228_prev#10264, ##D_reached#10250_new#10276, ##G_L#10231_stored#10429, ##G_L#10231_stored#10442, ##active#10263_alt#10402, ##active#10263_use_dense#10406, ##active#10265_alt#10450, #G_H#10234, #G_L#10231, #active#10263, #active#10265, #bucket#10246, #delta#10226, #hi#10249, #lo#10248, #start#10227, D
# reuses kernel_1fac178248154d6ab2c32b637f3fe57d

# block kernel 99
# arguments: ###D_reached#10250_new#10276_alt#10418 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#10228_prev#10262 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#10248 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10249 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#10250_new#10276_in_dense#10421 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#10228_prev#10264 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#10250_new#10276 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10231_stored#10429 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#10231_stored#10442 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#10263_use_dense#10406 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#10265_alt#10450 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#10234 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10231 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#10263 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#10265 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#10246 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#10226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#10227 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##active#10263_alt#10402 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##lo#10248_local#16067 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#10249_local#16070 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ###D_reached#10250_new#10276_alt#10418, ###D_reached#10250_new#10276_in_dense#10421, ##D_bucket#10228_prev#10262, ##D_bucket#10228_prev#10264, ##D_reached#10250_new#10276, ##G_L#10231_stored#10429, ##G_L#10231_stored#10442, ##active#10263_alt#10402, ##active#10263_use_dense#10406, ##active#10265_alt#10450, #G_H#10234, #G_L#10231, #active#10263, #active#10265, #bucket#10246, #delta#10226, #hi#10249, #lo#10248, #start#10227, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Scalar{0.0, Float64}(0.0)
        v21 = Finch.Scalar{0.0, Float64}(0.0)
        v22 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_f07e34c3925441caaa68f57a382e00af(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v20 .= 0.0
        v20[] := v3[]
        v21 .= 0.0
        v21[] := v4[]
        v19 .= Inf
        for v44 = 1:v22
            for v45 = 1:v23
                let v46 = v2[v45,v44]
                    let v47 = v1[v45,v44]
                        let v48 = v0[v45,v44]
                            if !isequal(ifelse(Finch.and(!isequal(v48,Inf),!isequal(v47,ifelse(Finch.and((v46 >= v20[]),(v46 < v21[])),v46,Inf))),ifelse(Finch.and((v46 >= v20[]),(v46 < v21[])),v46,Inf),Inf),Inf)
                                v19[v45,v44] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v48,Inf),!isequal(v47,ifelse(Finch.and((v46 >= v20[]),(v46 < v21[])),v46,Inf))),ifelse(Finch.and((v46 >= v20[]),(v46 < v21[])),v46,Inf),Inf)
                            end
                        end
                    end
                end
            end
        end
        return v0,v5,v1,v6,v7,v8,v9,v19,v10,v11,v12,v13,v14,v15,v16,v17,v4,v3,v18,v2
    end
end)

# block kernel 100
# arguments: ##active#10263_use_dense#10406 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#10250_new#10276_alt#10418 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10250_new#10276_in_dense#10421 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#10228_prev#10262 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#10228_prev#10264 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#10250_new#10276 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10231_stored#10429 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#10231_stored#10442 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#10263_alt#10402 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#10265_alt#10450 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#10234 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10231 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#10263 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#10265 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#10246 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#10226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10249 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#10248 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#10227 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#10263_in_dense#10405 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#10250_new#10276_alt#10418, ###D_reached#10250_new#10276_in_dense#10421, ##D_bucket#10228_prev#10262, ##D_bucket#10228_prev#10264, ##D_reached#10250_new#10276, ##G_L#10231_stored#10429, ##G_L#10231_stored#10442, ##active#10263_alt#10402, ##active#10263_in_dense#10405, ##active#10263_use_dense#10406, ##active#10265_alt#10450, #G_H#10234, #G_L#10231, #active#10263, #active#10265, #bucket#10246, #delta#10226, #hi#10249, #lo#10248, #start#10227, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_e6cd7a7d118a4b15a21a42e2dd23e7bd(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v20 .= false
        v20[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v20,v0,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19
    end
end)

# block kernel 101
# arguments: #active#10263 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#10248 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10249 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#10228_prev#10262 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10250_new#10276_alt#10418 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10250_new#10276_in_dense#10421 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#10228_prev#10264 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#10250_new#10276 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10231_stored#10429 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#10231_stored#10442 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#10263_alt#10402 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#10263_in_dense#10405 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#10265_alt#10450 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#10234 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10231 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#10265 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#10246 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#10226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#10227 :: FiberTensorFType(ElementLevelFType(fv=inf)), #changed#10277 :: FiberTensorFType(ElementLevelFType(fv=False)), ##lo#10248_local#16277 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#10249_local#16280 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##changed#10277_local#16283 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ###D_reached#10250_new#10276_alt#10418, ###D_reached#10250_new#10276_in_dense#10421, ##D_bucket#10228_prev#10262, ##D_bucket#10228_prev#10264, ##D_reached#10250_new#10276, ##G_L#10231_stored#10429, ##G_L#10231_stored#10442, ##active#10263_alt#10402, ##active#10263_in_dense#10405, ##active#10265_alt#10450, #G_H#10234, #G_L#10231, #active#10263, #active#10265, #bucket#10246, #changed#10277, #delta#10226, #hi#10249, #lo#10248, #start#10227, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v21 = Finch.Scalar{0.0, Float64}(0.0)
        v22 = Finch.Scalar{0.0, Float64}(0.0)
        v23 = Finch.Scalar{false, Bool}(false)
        v24 = 1
        v25 = 1
    Finch.@finch_kernel function kernel_1e980b7715a84549b5204ac4994ffa84(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25)
        v21 .= 0.0
        v21[] := v2[]
        v22 .= 0.0
        v22[] := v3[]
        v23 .= false
        for v46 = 1:v24
            for v47 = 1:v25
                let v48 = v1[v47,v46]
                    let v49 = v0[v47,v46]
                        if !isequal(v49,Inf)
                            v4[v47,v46] := ifelse(Finch.and((v48 >= v21[]),(v48 < v22[])),v48,Inf)
                        end
                        v23[] |= !isequal(v49,Inf)
                    end
                end
            end
        end
        v20 .= false
        v20[] := v23[]
        return v5,v6,v4,v7,v8,v9,v10,v11,v12,v13,v14,v15,v0,v16,v17,v20,v18,v3,v2,v19,v1
    end
end)

# block kernel 102
# arguments: ##active#10263_alt#10402 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#10248 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10249 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#10228_prev#10262 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10250_new#10276_alt#10418 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10250_new#10276_in_dense#10421 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#10228_prev#10264 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#10250_new#10276 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10231_stored#10429 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#10231_stored#10442 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#10263_in_dense#10405 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#10265_alt#10450 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#10234 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10231 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#10263 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#10265 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#10246 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#10226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#10227 :: FiberTensorFType(ElementLevelFType(fv=inf)), #changed#10277 :: FiberTensorFType(ElementLevelFType(fv=False)), ##lo#10248_local#16354 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#10249_local#16357 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##changed#10277_local#16360 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ###D_reached#10250_new#10276_alt#10418, ###D_reached#10250_new#10276_in_dense#10421, ##D_bucket#10228_prev#10262, ##D_bucket#10228_prev#10264, ##D_reached#10250_new#10276, ##G_L#10231_stored#10429, ##G_L#10231_stored#10442, ##active#10263_alt#10402, ##active#10263_in_dense#10405, ##active#10265_alt#10450, #G_H#10234, #G_L#10231, #active#10263, #active#10265, #bucket#10246, #changed#10277, #delta#10226, #hi#10249, #lo#10248, #start#10227, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v21 = Finch.Scalar{0.0, Float64}(0.0)
        v22 = Finch.Scalar{0.0, Float64}(0.0)
        v23 = Finch.Scalar{false, Bool}(false)
        v24 = 1
        v25 = 1
    Finch.@finch_kernel function kernel_dd659446cf294fadad01014ef041e414(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25)
        v21 .= 0.0
        v21[] := v2[]
        v22 .= 0.0
        v22[] := v3[]
        v23 .= false
        for v46 = 1:v24
            for v47 = 1:v25
                let v48 = v1[v47,v46]
                    let v49 = v0[v47,v46]
                        if !isequal(v49,Inf)
                            v4[v47,v46] := ifelse(Finch.and((v48 >= v21[]),(v48 < v22[])),v48,Inf)
                        end
                        v23[] |= !isequal(v49,Inf)
                    end
                end
            end
        end
        v20 .= false
        v20[] := v23[]
        return v5,v6,v4,v7,v8,v9,v10,v0,v11,v12,v13,v14,v15,v16,v17,v20,v18,v3,v2,v19,v1
    end
end)

# block kernel 103
# arguments: ##active#10263_in_dense#10405 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#10250_new#10276_alt#10418 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10250_new#10276_in_dense#10421 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#10228_prev#10264 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#10250_new#10276 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10231_stored#10429 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#10231_stored#10442 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#10263_alt#10402 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#10265_alt#10450 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#10234 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10231 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#10265 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#10246 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#10226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10249 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#10248 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#10227 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#10263_in_alt#10417 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#10250_new#10276_alt#10418, ###D_reached#10250_new#10276_in_dense#10421, ##D_bucket#10228_prev#10264, ##D_reached#10250_new#10276, ##G_L#10231_stored#10429, ##G_L#10231_stored#10442, ##active#10263_alt#10402, ##active#10263_in_alt#10417, ##active#10265_alt#10450, #G_H#10234, #G_L#10231, #active#10265, #bucket#10246, #delta#10226, #hi#10249, #lo#10248, #start#10227, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_5b157446774148c19d537d51ab76fd9c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v2,v3,v4,v5,v6,v7,v18,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17
    end
end)

# block kernel 104
# arguments: ###D_reached#10250_new#10276_in_dense#10421 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#10250_new#10276_alt#10418 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#10228_prev#10264 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#10250_new#10276 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10231_stored#10429 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#10231_stored#10442 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#10263_alt#10402 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#10265_alt#10450 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#10234 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10231 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#10265 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#10246 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#10226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10249 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#10248 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#10227 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10250_new#10276_in_alt#10449 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#10250_new#10276_alt#10418, ###D_reached#10250_new#10276_in_alt#10449, ##D_bucket#10228_prev#10264, ##D_reached#10250_new#10276, ##G_L#10231_stored#10429, ##G_L#10231_stored#10442, ##active#10263_alt#10402, ##active#10265_alt#10450, #G_H#10234, #G_L#10231, #active#10265, #bucket#10246, #delta#10226, #hi#10249, #lo#10248, #start#10227, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_3bc7c4df6a2741c883fbb7a2eeb70d1e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v17,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 105
# arguments: ###D_reached#10250_new#10276_alt#10418 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#10228_prev#10264 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10231_stored#10429 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#10231_stored#10442 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#10263_alt#10402 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#10265_alt#10450 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#10234 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10231 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#10265 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#10246 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#10226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10249 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#10248 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#10227 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#10250_new#10276 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10250_new#10276_nnz_count#10422 :: FiberTensorFType(ElementLevelFType(fv=0)), ####D_reached#10250_new#10276_nnz_count#10422_local#16471 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ###D_reached#10250_new#10276_alt#10418, ##D_bucket#10228_prev#10264, ##D_reached#10250_new#10276, ##G_L#10231_stored#10429, ##G_L#10231_stored#10442, ##active#10263_alt#10402, ##active#10265_alt#10450, #G_H#10234, #G_L#10231, #active#10265, #bucket#10246, #delta#10226, #hi#10249, #lo#10248, #start#10227, D, ###D_reached#10250_new#10276_nnz_count#10422
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Scalar{0, Int64}(0)
        v18 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_bcf871e0dc4e4231a7177484be8ea3ee(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v15 .= Inf
        v17 .= 0
        for v36 = 1:v18
            for v37 = 1:v19
                let v38 = v0[v37,v36]
                    v15[v37,v36] <<Finch.initwrite(Inf)>>= v38
                    v17[] += !isequal(v38,Inf)
                end
            end
        end
        v16 .= 0
        v16[] := v17[]
        return v0,v1,v15,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16
    end
end)

# block kernel 106
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#10248 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10249 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#10250_new#10276_alt#10418 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#10228_prev#10264 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#10250_new#10276 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10231_stored#10429 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#10231_stored#10442 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#10263_alt#10402 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#10265_alt#10450 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#10234 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10231 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#10265 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#10246 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#10226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#10227 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket#10228 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##lo#10248_local#16530 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#10249_local#16533 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ###D_reached#10250_new#10276_alt#10418, ##D_bucket#10228_prev#10264, ##D_reached#10250_new#10276, ##G_L#10231_stored#10429, ##G_L#10231_stored#10442, ##active#10263_alt#10402, ##active#10265_alt#10450, #D_bucket#10228, #G_H#10234, #G_L#10231, #active#10265, #bucket#10246, #delta#10226, #start#10227, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v17 = Finch.Scalar{0.0, Float64}(0.0)
        v18 = Finch.Scalar{0.0, Float64}(0.0)
        v19 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_1d090a0cb0034999bf188eeb399cf7cc(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v17 .= 0.0
        v17[] := v1[]
        v18 .= 0.0
        v18[] := v2[]
        v16 .= Inf
        for v39 = 1:v19
            for v40 = 1:v20
                let v41 = v0[v40,v39]
                    v16[v40,v39] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v41 >= v17[]),(v41 < v18[])),v41,Inf)
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v16,v10,v11,v12,v13,v14,v15,v0
    end
end)

# block kernel 107
# arguments: ##D_bucket#10228_stored#10458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#10228_stored#10459 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#10265_size#10456 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#10265_size#10457 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#10250_new#10276_alt#10418 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#10228_prev#10264 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#10250_new#10276 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10231_stored#10429 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#10231_stored#10442 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#10263_alt#10402 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#10265_alt#10450 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#10228 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#10234 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10231 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#10265 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#10246 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#10226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#10227 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#10265_est#10460 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#10265_use_dense#10455 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#10250_new#10276_alt#10418, ##D_bucket#10228_prev#10264, ##D_reached#10250_new#10276, ##G_L#10231_stored#10429, ##G_L#10231_stored#10442, ##active#10263_alt#10402, ##active#10265_alt#10450, ##active#10265_use_dense#10455, #D_bucket#10228, #G_H#10234, #G_L#10231, #active#10265, #bucket#10246, #delta#10226, #start#10227, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_f2688d26aae94ccb9d36bf80760e2a13(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v19[] := min((v0[] * v1[]),(v2[] * v3[]))
        v20[] := (v19[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v6,v7,v8,v9,v10,v20,v11,v12,v13,v14,v15,v16,v17,v18
    end
end)

# block kernel 108
# arguments: ##D_bucket#10228_prev#10264 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#10228 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10250_new#10276_alt#10418 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#10250_new#10276 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10231_stored#10429 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#10231_stored#10442 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#10263_alt#10402 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#10265_alt#10450 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#10234 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10231 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#10246 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#10226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#10227 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#10265 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#10265_nnz_count#10454 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#10265_nnz_count#10454_local#16652 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ###D_reached#10250_new#10276_alt#10418, ##D_bucket#10228_prev#10264, ##D_reached#10250_new#10276, ##G_L#10231_stored#10429, ##G_L#10231_stored#10442, ##active#10263_alt#10402, ##active#10265_alt#10450, #D_bucket#10228, #G_H#10234, #G_L#10231, #active#10265, #bucket#10246, #delta#10226, #start#10227, D, ##active#10265_nnz_count#10454
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Scalar{0, Int64}(0)
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_1f35edce4e894a679ccb00a615589cf8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v14 .= Inf
        v16 .= 0
        for v37 = 1:v17
            for v38 = 1:v18
                let v39 = v1[v38,v37]
                    let v40 = v0[v38,v37]
                        v14[v38,v37] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v40,v39),v39,Inf)
                        v16[] += !isequal(ifelse(!isequal(v40,v39),v39,Inf),Inf)
                    end
                end
            end
        end
        v15 .= 0
        v15[] := v16[]
        return v2,v0,v3,v4,v5,v6,v7,v1,v8,v9,v14,v10,v11,v12,v13,v15
    end
end)

# block kernel 109
# arguments: ##active#10265_stored#10461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#10265_stored#10462 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#10265_size#10463 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#10265_size#10464 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#10250_new#10276_alt#10418 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#10228_prev#10264 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#10250_new#10276 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10231_stored#10429 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#10231_stored#10442 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#10263_alt#10402 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#10265_alt#10450 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#10228 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#10234 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10231 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#10265 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#10246 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#10226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#10227 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#10265_use_dense#10455 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#10265_to_sparse#10465 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#10250_new#10276_alt#10418, ##D_bucket#10228_prev#10264, ##D_reached#10250_new#10276, ##G_L#10231_stored#10429, ##G_L#10231_stored#10442, ##active#10263_alt#10402, ##active#10265_alt#10450, ##active#10265_to_sparse#10465, ##active#10265_use_dense#10455, #D_bucket#10228, #G_H#10234, #G_L#10231, #active#10265, #bucket#10246, #delta#10226, #start#10227, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v20 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_73d462ffa9c34417a5d20b0571df28f7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v19[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v20 .= false
        v20[] <<Finch.initwrite(false)>>= !(v19[])
        return v4,v5,v6,v7,v8,v9,v10,v20,v19,v11,v12,v13,v14,v15,v16,v17,v18
    end
end)

# block kernel 110
# arguments: #active#10265 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10250_new#10276_alt#10418 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#10228_prev#10264 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#10250_new#10276 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10231_stored#10429 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#10231_stored#10442 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#10263_alt#10402 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#10265_use_dense#10455 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#10228 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#10234 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10231 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#10246 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#10226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#10227 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#10265_alt#10450 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#10250_new#10276_alt#10418, ##D_bucket#10228_prev#10264, ##D_reached#10250_new#10276, ##G_L#10231_stored#10429, ##G_L#10231_stored#10442, ##active#10263_alt#10402, ##active#10265_alt#10450, ##active#10265_use_dense#10455, #D_bucket#10228, #G_H#10234, #G_L#10231, #active#10265, #bucket#10246, #delta#10226, #start#10227, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_607e933f0e724c058d970b5af718dd26(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v15 .= Inf
        for v36 = 1:v16
            for v37 = 1:v17
                let v38 = v0[v37,v36]
                    if !isequal(v38,Inf)
                        v15[v37,v36] <<Finch.initwrite(Inf)>>= v38
                    end
                end
            end
        end
        return v1,v2,v3,v4,v5,v6,v15,v7,v8,v9,v10,v0,v11,v12,v13,v14
    end
end)

# block kernel 111
# arguments: ##D_bucket#10228_prev#10264 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#10228 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10250_new#10276_alt#10418 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#10250_new#10276 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10231_stored#10429 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#10231_stored#10442 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#10263_alt#10402 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#10265_use_dense#10455 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#10234 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10231 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#10265 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#10246 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#10226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#10227 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#10265_alt#10450 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#10250_new#10276_alt#10418, ##D_bucket#10228_prev#10264, ##D_reached#10250_new#10276, ##G_L#10231_stored#10429, ##G_L#10231_stored#10442, ##active#10263_alt#10402, ##active#10265_alt#10450, ##active#10265_use_dense#10455, #D_bucket#10228, #G_H#10234, #G_L#10231, #active#10265, #bucket#10246, #delta#10226, #start#10227, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_e562b35bc42a428485823ea53fcc1299(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v15 .= Inf
        for v36 = 1:v16
            for v37 = 1:v17
                let v38 = v1[v37,v36]
                    let v39 = v0[v37,v36]
                        if !isequal(ifelse(!isequal(v39,v38),v38,Inf),Inf)
                            v15[v37,v36] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v39,v38),v38,Inf)
                        end
                    end
                end
            end
        end
        return v2,v0,v3,v4,v5,v6,v15,v7,v1,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 112
# arguments: ##active#10265_use_dense#10455 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#10250_new#10276_alt#10418 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#10228_prev#10264 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#10250_new#10276 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10231_stored#10429 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#10231_stored#10442 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#10263_alt#10402 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#10265_alt#10450 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#10228 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#10234 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10231 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#10265 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#10246 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#10226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#10227 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#10265_in_dense#10453 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#10250_new#10276_alt#10418, ##D_bucket#10228_prev#10264, ##D_reached#10250_new#10276, ##G_L#10231_stored#10429, ##G_L#10231_stored#10442, ##active#10263_alt#10402, ##active#10265_alt#10450, ##active#10265_in_dense#10453, ##active#10265_use_dense#10455, #D_bucket#10228, #G_H#10234, #G_L#10231, #active#10265, #bucket#10246, #delta#10226, #start#10227, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_65a044da986e4c8e816c2828373aa962(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v16,v0,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 113
# arguments: #active#10265 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#10228 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#10228_prev#10264 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#10234 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10250_new#10276_alt#10418 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#10250_new#10276 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10231_stored#10429 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#10231_stored#10442 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#10263_alt#10402 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#10265_alt#10450 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#10265_in_dense#10453 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_L#10231 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#10246 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#10226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#10227 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#10253 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#10250_new#10276_alt#10418, ##D_bucket#10228_prev#10264, ##D_reached#10250_new#10276, ##G_L#10231_stored#10429, ##G_L#10231_stored#10442, ##active#10263_alt#10402, ##active#10265_alt#10450, ##active#10265_in_dense#10453, #D_reached_heavy#10253, #G_H#10234, #G_L#10231, #active#10265, #bucket#10246, #delta#10226, #start#10227, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = 1
        v18 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_a05f64a331b24d09b60a95ac79495197(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v24)
        v16 .= Inf
        for v39 = 1:v17
            for v40 = 1:v18
                let v41 = v0[v40,v39]
                    if !isequal(v41,Inf)
                        v2[v40,v39] := v1[v40,v39]
                    end
                    if !isequal(v41,Inf)
                        for v42 = 1:v24
                            let v43 = v3[v42,v40]
                                if !isequal((v41 + v43),Inf)
                                    v16[v42,v39] <<min>>= (v41 + v43)
                                end
                            end
                        end
                    end
                end
            end
        end
        return v4,v2,v5,v6,v7,v8,v9,v10,v16,v3,v11,v0,v12,v13,v14,v15
    end
end)

# block kernel 114
# arguments: ##active#10265_alt#10450 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#10228 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#10228_prev#10264 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#10234 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#10250_new#10276_alt#10418 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#10250_new#10276 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10231_stored#10429 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#10231_stored#10442 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#10263_alt#10402 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#10265_in_dense#10453 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_L#10231 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#10265 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#10246 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#10226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#10227 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#10253 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#10250_new#10276_alt#10418, ##D_bucket#10228_prev#10264, ##D_reached#10250_new#10276, ##G_L#10231_stored#10429, ##G_L#10231_stored#10442, ##active#10263_alt#10402, ##active#10265_alt#10450, ##active#10265_in_dense#10453, #D_reached_heavy#10253, #G_H#10234, #G_L#10231, #active#10265, #bucket#10246, #delta#10226, #start#10227, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = 1
        v18 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_7c2ce9c886d644f4b62ab54bc19e0926(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v24)
        v16 .= Inf
        for v39 = 1:v17
            for v40 = 1:v18
                let v41 = v0[v40,v39]
                    if !isequal(v41,Inf)
                        v2[v40,v39] := v1[v40,v39]
                    end
                    if !isequal(v41,Inf)
                        for v42 = 1:v24
                            let v43 = v3[v42,v40]
                                if !isequal((v41 + v43),Inf)
                                    v16[v42,v39] <<min>>= (v41 + v43)
                                end
                            end
                        end
                    end
                end
            end
        end
        return v4,v2,v5,v6,v7,v8,v0,v9,v16,v3,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 115
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#10253 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #bucket#10246 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#10227 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#10226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#10250_new#10276_alt#10418 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#10228_prev#10264 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#10250_new#10276 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10231_stored#10429 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#10231_stored#10442 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#10263_alt#10402 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#10265_alt#10450 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#10265_in_dense#10453 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#10234 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10231 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#10265 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #remaining#10247 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#10256 :: FiberTensorFType(ElementLevelFType(fv=False)), ##bucket#10246_local#17061 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64), ##start#10227_local#17064 :: LocalScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64), ##delta#10226_local#17067 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##remaining#10247_local#17070 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ###D_reached#10250_new#10276_alt#10418, ##D_bucket#10228_prev#10264, ##D_reached#10250_new#10276, ##G_L#10231_stored#10429, ##G_L#10231_stored#10442, ##active#10263_alt#10402, ##active#10265_alt#10450, ##active#10265_in_dense#10453, #G_H#10234, #G_L#10231, #active#10265, #bucket#10246, #condition#10256, #delta#10226, #start#10227, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Scalar{0, Int64}(0)
        v19 = Finch.Scalar{Inf, Float64}(Inf)
        v20 = Finch.Scalar{0.0, Float64}(0.0)
        v21 = Finch.Scalar{0, Int64}(0)
        v22 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_d564e517158640c08ee52d92354baa3a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v18 .= 0
        v18[] := v2[]
        v19 .= Inf
        v19[] := v3[]
        v20 .= 0.0
        v20[] := v4[]
        for v42 = 1:v22
            for v43 = 1:v23
                v0[v43,v42] <<min>>= v1[v43,v42]
            end
        end
        v18[] += 1
        v21 .= 0
        for v44 = 1:v22
            for v45 = 1:v23
                let v46 = v0[v45,v44]
                    v21[] += Finch.and((v46 >= (v19[] + (v18[] * v20[]))),!isequal(v46,Inf))
                end
            end
        end
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= (v21[] > 0)
        v2 .= 0
        v2[] := v18[]
        return v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v2,v17,v4,v3,v0
    end
end)

# block kernel 116
# arguments: ##active#10265_in_dense#10453 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#10265_in_alt#10466 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#10265_in_alt#10466, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_cff8081385a0416a892cd4371b90ab63(v0,v1,v2)
        v2 .= false
        v2[] <<Finch.initwrite(false)>>= !(v0[])
        return v2,v1
    end
end)

# block kernel 117
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#10267 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#10266 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#10267_nnz_count#10471 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#10267_nnz_count#10471_local#10588 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: #D_prev#10266, #active#10267, D, D_new, G, ##active#10267_nnz_count#10471
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Scalar{0, Int64}(0)
        v7 = 1
        v8 = 1
    Finch.@finch_kernel function kernel_8cb760c519734889bf537496b17e7522(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v3 .= Inf
        v6 .= 0
        v4 .= Inf
        for v17 = 1:v7
            for v18 = 1:v8
                let v19 = v0[v18,v17]
                    v3[v18,v17] <<Finch.initwrite(Inf)>>= v19
                    v6[] += !isequal(v19,Inf)
                    v4[v18,v17] <<Finch.initwrite(Inf)>>= v19
                end
            end
        end
        v5 .= 0
        v5[] := v6[]
        return v4,v3,v0,v1,v2,v5
    end
end)

# block kernel 118
# arguments: #D_new_new#10296 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#10266 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#10267 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#10297 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_new_new#10296, #D_prev#10266, #active#10267, #changed#10297, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_4c8a4e909b7948dbab823859054d4ffb(v0,v1,v2,v3,v4,v5)
        v5[] := true
        return v0,v1,v2,v5,v3,v4
    end
end)

# block kernel 119
# arguments: ##active#10267_alt#10467 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#10296 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#10266 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#10267 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #changed#10297 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#10267_in_dense#10470 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#10267_alt#10467, ##active#10267_in_dense#10470, #D_new_new#10296, #D_prev#10266, #active#10267, #changed#10297, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_9fd6b763b14849f18dd0204c919771da(v0,v1,v2,v3,v4,v5,v6,v7)
        v7[] := true
        return v0,v7,v1,v2,v3,v4,v5,v6
    end
end)

# block kernel 120
# arguments: ##D_new_new#10296_alt#10486 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#10267_alt#10467 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#10267_in_dense#10470 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#10296 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#10266 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#10267 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #changed#10297 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#10296_in_dense#10489 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#10296_alt#10486, ##D_new_new#10296_in_dense#10489, ##active#10267_alt#10467, ##active#10267_in_dense#10470, #D_new_new#10296, #D_prev#10266, #active#10267, #changed#10297, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_82a255d2d23e4590af3a29b8c30d85da(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v9[] := true
        return v0,v9,v1,v2,v3,v4,v5,v6,v7,v8
    end
end)

# block kernel 121
# arguments: ##active#10267_stored#10494 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#10267_stored#10495 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#10496 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#10497 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#10296_size#10492 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#10296_size#10493 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#10296_alt#10486 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#10267_alt#10467 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#10296 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#10266 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#10510 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#10267 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#10296_est#10498 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#10296_use_dense#10491 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#10296_alt#10486, ##D_new_new#10296_use_dense#10491, ##active#10267_alt#10467, #D_new_new#10296, #D_prev#10266, #G_stored#10497, #G_stored#10510, #active#10267, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_20cc74b959db45048b70caed3c3d0cff(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14[] := min(((max(v0[],1) * max(min(v1[],v2[]),1)) * max(v3[],1)),(v4[] * v5[]))
        v15[] := (v14[] > (0.04 * (v4[] * v5[])))
        return v6,v15,v7,v8,v9,v3,v10,v11,v12,v13
    end
end)

# block kernel 122
# arguments: #active#10267 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#10296_alt#10486 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#10267_alt#10467 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#10266 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#10497 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10510 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#10296 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#10296_nnz_count#10490 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_new_new#10296_nnz_count#10490_local#17252 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##D_new_new#10296_alt#10486, ##active#10267_alt#10467, #D_new_new#10296, #D_prev#10266, #G_stored#10497, #G_stored#10510, #active#10267, D, G, ##D_new_new#10296_nnz_count#10490
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = 1
        v12 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_7d87345e8d734519847d1346f6030c28(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14)
        v8 .= Inf
        for v25 = 1:v11
            for v26 = 1:v12
                let v27 = v0[v26,v25]
                    if !isequal(v27,Inf)
                        for v28 = 1:v14
                            v8[v28,v25] <<min>>= (v27 + v1[v28,v26])
                        end
                    end
                end
            end
        end
        v10 .= 0
        for v29 = 1:v11
            for v30 = 1:v14
                v10[] += !isequal(v8[v30,v29],Inf)
            end
        end
        v9 .= 0
        v9[] := v10[]
        return v2,v3,v8,v4,v5,v6,v0,v7,v1,v9
    end
end)

# block kernel 123
# arguments: ##D_new_new#10296_stored#10499 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#10296_stored#10500 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#10296_size#10501 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#10296_size#10502 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#10296_alt#10486 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#10267_alt#10467 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#10296 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#10266 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#10497 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10510 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#10267 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#10296_use_dense#10491 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#10296_to_sparse#10503 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#10296_alt#10486, ##D_new_new#10296_to_sparse#10503, ##D_new_new#10296_use_dense#10491, ##active#10267_alt#10467, #D_new_new#10296, #D_prev#10266, #G_stored#10497, #G_stored#10510, #active#10267, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_0266146a6b724fa5bb525d6fb3e63de1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v13[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= !(v13[])
        return v4,v14,v13,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 124
# arguments: #D_new_new#10296 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#10296_use_dense#10491 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#10267_alt#10467 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#10266 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#10497 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10510 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#10267 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#10296_alt#10486 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#10296_alt#10486, ##D_new_new#10296_use_dense#10491, ##active#10267_alt#10467, #D_new_new#10296, #D_prev#10266, #G_stored#10497, #G_stored#10510, #active#10267, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = 1
        v11 = 1
    Finch.@finch_kernel function kernel_33ab7025b15b438b8861c51900c807eb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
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

# block kernel 125
# arguments: #active#10267 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#10296_use_dense#10491 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#10267_alt#10467 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#10296 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#10266 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#10497 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10510 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#10296_alt#10486 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#10296_alt#10486, ##D_new_new#10296_use_dense#10491, ##active#10267_alt#10467, #D_new_new#10296, #D_prev#10266, #G_stored#10497, #G_stored#10510, #active#10267, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = 1
        v11 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_0584fbc268b543b8b3daa6f67aa41129(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13)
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

# block kernel 126
# arguments: ##D_new_new#10296_use_dense#10491 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#10296_alt#10486 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#10267_alt#10467 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#10296 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#10266 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#10497 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10510 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#10267 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#10296_in_dense#10489 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#10296_alt#10486, ##D_new_new#10296_in_dense#10489, ##active#10267_alt#10467, #D_new_new#10296, #D_prev#10266, #G_stored#10497, #G_stored#10510, #active#10267, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_3d7ba78f63374f7ebafbc8d6911cdbee(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10 .= false
        v10[] <<Finch.initwrite(false)>>= v0[]
        return v1,v10,v2,v3,v4,v5,v6,v7,v8,v9
    end
end)

# block kernel 127
# arguments: ###active#10267_alt#10467_size#10507 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#10267_alt#10467_stored#10508 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#10509 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#10510 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#10296_size#10505 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#10296_size#10506 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#10296_alt#10486 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#10267_alt#10467 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#10296 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#10266 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#10497 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#10267 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#10296_est#10511 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#10296_use_dense#10504 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#10296_alt#10486, ##D_new_new#10296_use_dense#10504, ##active#10267_alt#10467, #D_new_new#10296, #D_prev#10266, #G_stored#10497, #G_stored#10510, #active#10267, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_7f0be2d9039b476584296be1fa8e19a8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14[] := min(((max(v0[],1) * max(min(v1[],v2[]),1)) * max(v3[],1)),(v4[] * v5[]))
        v15[] := (v14[] > (0.04 * (v4[] * v5[])))
        return v6,v15,v7,v8,v9,v10,v3,v11,v12,v13
    end
end)

# block kernel 128
# arguments: ##active#10267_alt#10467 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#10296_alt#10486 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#10266 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#10497 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10510 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#10267 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#10296 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#10296_nnz_count#10490 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_new_new#10296_nnz_count#10490_local#17493 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##D_new_new#10296_alt#10486, ##active#10267_alt#10467, #D_new_new#10296, #D_prev#10266, #G_stored#10497, #G_stored#10510, #active#10267, D, G, ##D_new_new#10296_nnz_count#10490
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = 1
        v12 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_af0dd6d1ccf4431880bf41883433a160(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14)
        v8 .= Inf
        for v25 = 1:v11
            for v26 = 1:v12
                let v27 = v0[v26,v25]
                    if !isequal(v27,Inf)
                        for v28 = 1:v14
                            v8[v28,v25] <<min>>= (v27 + v1[v28,v26])
                        end
                    end
                end
            end
        end
        v10 .= 0
        for v29 = 1:v11
            for v30 = 1:v14
                v10[] += !isequal(v8[v30,v29],Inf)
            end
        end
        v9 .= 0
        v9[] := v10[]
        return v2,v0,v8,v3,v4,v5,v6,v7,v1,v9
    end
end)

# block kernel 129
# arguments: ##D_new_new#10296_stored#10512 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#10296_stored#10513 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#10296_size#10514 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#10296_size#10515 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#10296_alt#10486 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#10267_alt#10467 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#10296 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#10266 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#10497 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10510 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#10267 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#10296_use_dense#10504 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#10296_to_sparse#10516 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#10296_alt#10486, ##D_new_new#10296_to_sparse#10516, ##D_new_new#10296_use_dense#10504, ##active#10267_alt#10467, #D_new_new#10296, #D_prev#10266, #G_stored#10497, #G_stored#10510, #active#10267, D, G
# reuses kernel_0266146a6b724fa5bb525d6fb3e63de1

# block kernel 130
# arguments: #D_new_new#10296 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#10296_use_dense#10504 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#10267_alt#10467 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#10266 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#10497 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10510 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#10267 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#10296_alt#10486 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#10296_alt#10486, ##D_new_new#10296_use_dense#10504, ##active#10267_alt#10467, #D_new_new#10296, #D_prev#10266, #G_stored#10497, #G_stored#10510, #active#10267, D, G
# reuses kernel_33ab7025b15b438b8861c51900c807eb

# block kernel 131
# arguments: ##active#10267_alt#10467 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#10296_use_dense#10504 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#10296 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#10266 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#10497 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10510 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#10267 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#10296_alt#10486 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#10296_alt#10486, ##D_new_new#10296_use_dense#10504, ##active#10267_alt#10467, #D_new_new#10296, #D_prev#10266, #G_stored#10497, #G_stored#10510, #active#10267, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = 1
        v11 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_5f5551ef98844b2eb586b304ba173ac1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13)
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

# block kernel 132
# arguments: ##D_new_new#10296_use_dense#10504 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#10296_alt#10486 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#10267_alt#10467 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#10296 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#10266 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#10497 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10510 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#10267 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#10296_in_dense#10489 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#10296_alt#10486, ##D_new_new#10296_in_dense#10489, ##active#10267_alt#10467, #D_new_new#10296, #D_prev#10266, #G_stored#10497, #G_stored#10510, #active#10267, D, G
# reuses kernel_3d7ba78f63374f7ebafbc8d6911cdbee

# block kernel 133
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#10296 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#10296_alt#10486 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#10296_in_dense#10489 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#10267_alt#10467 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#10266 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#10497 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10510 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#10267 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#10296_alt#10486, ##D_new_new#10296_in_dense#10489, ##active#10267_alt#10467, #D_new_new#10296, #D_prev#10266, #G_stored#10497, #G_stored#10510, #active#10267, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = 1
        v11 = 1
    Finch.@finch_kernel function kernel_72840b30275e4e00a8b51410db6524dd(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        for v24 = 1:v10
            for v25 = 1:v11
                v0[v25,v24] <<min>>= v1[v25,v24]
            end
        end
        return v2,v3,v4,v1,v5,v6,v7,v8,v0,v9
    end
end)

# block kernel 134
# arguments: #D_stored#10475 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_stored#10476 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#10296_stored#10477 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#10296_stored#10478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#10267_size#10473 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#10267_size#10474 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#10296_alt#10486 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#10296_in_dense#10489 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#10267_alt#10467 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#10296 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#10266 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#10497 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10510 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#10267 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#10267_est#10479 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#10267_use_dense#10472 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#10296_alt#10486, ##D_new_new#10296_in_dense#10489, ##active#10267_alt#10467, ##active#10267_use_dense#10472, #D_new_new#10296, #D_prev#10266, #G_stored#10497, #G_stored#10510, #active#10267, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_ee6652b5778e42a8ab03a5e7786716a8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16[] := min(min((v0[] * v1[]),(v2[] * v3[])),(v4[] * v5[]))
        v17[] := (v16[] > (0.04 * (v4[] * v5[])))
        return v6,v7,v8,v17,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 135
# arguments: #D_new_new#10296 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#10266 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#10296_alt#10486 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#10296_in_dense#10489 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#10267_alt#10467 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#10497 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10510 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#10267 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#10267_nnz_count#10471 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#10267_nnz_count#10471_local#17847 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##D_new_new#10296_alt#10486, ##D_new_new#10296_in_dense#10489, ##active#10267_alt#10467, #D_new_new#10296, #D_prev#10266, #G_stored#10497, #G_stored#10510, #active#10267, D, G, ##active#10267_nnz_count#10471
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_9263341f285d42259635e1c7ba637c2c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v9 .= Inf
        v11 .= 0
        for v26 = 1:v12
            for v27 = 1:v13
                let v28 = v2[v27,v26]
                    let v29 = v1[v27,v26]
                        let v30 = v0[v27,v26]
                            v9[v27,v26] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v30,Inf),!isequal(v29,v28)),v28,Inf)
                            v11[] += !isequal(ifelse(Finch.and(!isequal(v30,Inf),!isequal(v29,v28)),v28,Inf),Inf)
                        end
                    end
                end
            end
        end
        v10 .= 0
        v10[] := v11[]
        return v3,v4,v5,v0,v1,v6,v7,v9,v2,v8,v10
    end
end)

# block kernel 136
# arguments: ##active#10267_stored#10480 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#10267_stored#10481 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#10267_size#10482 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#10267_size#10483 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#10296_alt#10486 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#10296_in_dense#10489 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#10267_alt#10467 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#10296 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#10266 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#10497 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10510 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#10267 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#10267_use_dense#10472 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#10267_to_sparse#10484 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#10296_alt#10486, ##D_new_new#10296_in_dense#10489, ##active#10267_alt#10467, ##active#10267_to_sparse#10484, ##active#10267_use_dense#10472, #D_new_new#10296, #D_prev#10266, #G_stored#10497, #G_stored#10510, #active#10267, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_b03c7fdad8494559a0c1034244a792a3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= !(v14[])
        return v4,v5,v6,v15,v14,v7,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 137
# arguments: #active#10267 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#10296_alt#10486 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#10296_in_dense#10489 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#10267_use_dense#10472 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#10296 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#10266 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#10497 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10510 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#10267_alt#10467 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#10296_alt#10486, ##D_new_new#10296_in_dense#10489, ##active#10267_alt#10467, ##active#10267_use_dense#10472, #D_new_new#10296, #D_prev#10266, #G_stored#10497, #G_stored#10510, #active#10267, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_c6711bf4d9c94d1793b806dbd4280de4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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

# block kernel 138
# arguments: #D_new_new#10296 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#10266 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#10296_alt#10486 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#10296_in_dense#10489 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#10267_use_dense#10472 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#10497 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10510 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#10267 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#10267_alt#10467 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#10296_alt#10486, ##D_new_new#10296_in_dense#10489, ##active#10267_alt#10467, ##active#10267_use_dense#10472, #D_new_new#10296, #D_prev#10266, #G_stored#10497, #G_stored#10510, #active#10267, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_c4a4b44cd2814a5dacd920902b7c83e4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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

# block kernel 139
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#10296_alt#10486 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#10296_in_dense#10489 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#10267_alt#10467 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#10296 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#10266 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#10497 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10510 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#10267 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#10296_alt#10486, ##D_new_new#10296_in_dense#10489, ##active#10267_alt#10467, #D_new_new#10296, #D_prev#10266, #G_stored#10497, #G_stored#10510, #active#10267, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = 1
        v11 = 1
    Finch.@finch_kernel function kernel_510fb2916512400cba29bf09bd75c86a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        for v24 = 1:v10
            for v25 = 1:v11
                v0[v25,v24] <<min>>= v1[v25,v24]
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v0,v9
    end
end)

# block kernel 140
# arguments: #D_stored#10475 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_stored#10476 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#10296_stored#10477 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#10296_stored#10478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#10267_size#10473 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#10267_size#10474 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#10296_alt#10486 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#10296_in_dense#10489 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#10267_alt#10467 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#10296 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#10266 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#10497 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10510 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#10267 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#10267_est#10479 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#10267_use_dense#10472 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#10296_alt#10486, ##D_new_new#10296_in_dense#10489, ##active#10267_alt#10467, ##active#10267_use_dense#10472, #D_new_new#10296, #D_prev#10266, #G_stored#10497, #G_stored#10510, #active#10267, D, G
# reuses kernel_ee6652b5778e42a8ab03a5e7786716a8

# block kernel 141
# arguments: ##D_new_new#10296_alt#10486 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#10266 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#10296_in_dense#10489 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#10267_alt#10467 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#10296 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#10497 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10510 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#10267 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#10267_nnz_count#10471 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#10267_nnz_count#10471_local#18060 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##D_new_new#10296_alt#10486, ##D_new_new#10296_in_dense#10489, ##active#10267_alt#10467, #D_new_new#10296, #D_prev#10266, #G_stored#10497, #G_stored#10510, #active#10267, D, G, ##active#10267_nnz_count#10471
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_20969fc551014b55a88d06f6b5665d5d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v9 .= Inf
        v11 .= 0
        for v26 = 1:v12
            for v27 = 1:v13
                let v28 = v2[v27,v26]
                    let v29 = v1[v27,v26]
                        let v30 = v0[v27,v26]
                            v9[v27,v26] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v30,Inf),!isequal(v29,v28)),v28,Inf)
                            v11[] += !isequal(ifelse(Finch.and(!isequal(v30,Inf),!isequal(v29,v28)),v28,Inf),Inf)
                        end
                    end
                end
            end
        end
        v10 .= 0
        v10[] := v11[]
        return v0,v3,v4,v5,v1,v6,v7,v9,v2,v8,v10
    end
end)

# block kernel 142
# arguments: ##active#10267_stored#10480 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#10267_stored#10481 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#10267_size#10482 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#10267_size#10483 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#10296_alt#10486 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#10296_in_dense#10489 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#10267_alt#10467 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#10296 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#10266 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#10497 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10510 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#10267 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#10267_use_dense#10472 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#10267_to_sparse#10484 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#10296_alt#10486, ##D_new_new#10296_in_dense#10489, ##active#10267_alt#10467, ##active#10267_to_sparse#10484, ##active#10267_use_dense#10472, #D_new_new#10296, #D_prev#10266, #G_stored#10497, #G_stored#10510, #active#10267, D, G
# reuses kernel_b03c7fdad8494559a0c1034244a792a3

# block kernel 143
# arguments: #active#10267 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#10296_alt#10486 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#10296_in_dense#10489 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#10267_use_dense#10472 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#10296 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#10266 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#10497 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10510 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#10267_alt#10467 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#10296_alt#10486, ##D_new_new#10296_in_dense#10489, ##active#10267_alt#10467, ##active#10267_use_dense#10472, #D_new_new#10296, #D_prev#10266, #G_stored#10497, #G_stored#10510, #active#10267, D, G
# reuses kernel_c6711bf4d9c94d1793b806dbd4280de4

# block kernel 144
# arguments: ##D_new_new#10296_alt#10486 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#10266 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#10296_in_dense#10489 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#10267_use_dense#10472 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#10296 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#10497 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10510 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#10267 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#10267_alt#10467 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#10296_alt#10486, ##D_new_new#10296_in_dense#10489, ##active#10267_alt#10467, ##active#10267_use_dense#10472, #D_new_new#10296, #D_prev#10266, #G_stored#10497, #G_stored#10510, #active#10267, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_b3ac7eaeab4e4cfe9d6a17a43f5c9f9e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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

# block kernel 145
# arguments: ##active#10267_use_dense#10472 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#10296_alt#10486 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#10296_in_dense#10489 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#10267_alt#10467 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#10296 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#10266 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#10497 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10510 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#10267 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#10267_in_dense#10470 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#10296_alt#10486, ##D_new_new#10296_in_dense#10489, ##active#10267_alt#10467, ##active#10267_in_dense#10470, ##active#10267_use_dense#10472, #D_new_new#10296, #D_prev#10266, #G_stored#10497, #G_stored#10510, #active#10267, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_25d324492d074411bf35c5780df21f0e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v11,v0,v4,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 146
# arguments: #active#10267 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#10266 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#10296_alt#10486 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#10296_in_dense#10489 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#10267_alt#10467 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#10267_in_dense#10470 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#10296 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#10497 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10510 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#10297 :: FiberTensorFType(ElementLevelFType(fv=False)), ##changed#10297_local#18227 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##D_new_new#10296_alt#10486, ##D_new_new#10296_in_dense#10489, ##active#10267_alt#10467, ##active#10267_in_dense#10470, #D_new_new#10296, #D_prev#10266, #G_stored#10497, #G_stored#10510, #active#10267, #changed#10297, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Scalar{false, Bool}(false)
        v13 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_f5b55293f819477c99ccadaefd1d37c1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v12 .= false
        for v27 = 1:v13
            for v28 = 1:v14
                let v29 = v0[v28,v27]
                    if !isequal(v29,Inf)
                        v2[v28,v27] := v1[v28,v27]
                    end
                    v12[] |= !isequal(v29,Inf)
                end
            end
        end
        v11 .= false
        v11[] := v12[]
        return v3,v4,v5,v6,v7,v2,v8,v9,v0,v11,v1,v10
    end
end)

# block kernel 147
# arguments: ##active#10267_alt#10467 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#10266 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#10296_alt#10486 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#10296_in_dense#10489 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#10267_in_dense#10470 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#10296 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#10497 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10510 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#10267 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#10297 :: FiberTensorFType(ElementLevelFType(fv=False)), ##changed#10297_local#18272 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##D_new_new#10296_alt#10486, ##D_new_new#10296_in_dense#10489, ##active#10267_alt#10467, ##active#10267_in_dense#10470, #D_new_new#10296, #D_prev#10266, #G_stored#10497, #G_stored#10510, #active#10267, #changed#10297, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Scalar{false, Bool}(false)
        v13 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_2f5789d7d97343e192027db9b7a8af11(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v12 .= false
        for v27 = 1:v13
            for v28 = 1:v14
                let v29 = v0[v28,v27]
                    if !isequal(v29,Inf)
                        v2[v28,v27] := v1[v28,v27]
                    end
                    v12[] |= !isequal(v29,Inf)
                end
            end
        end
        v11 .= false
        v11[] := v12[]
        return v3,v4,v0,v5,v6,v2,v7,v8,v9,v11,v1,v10
    end
end)

# block kernel 148
# arguments: ##active#10267_in_dense#10470 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#10296_in_dense#10489 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#10267_in_alt#10485 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#10296_in_dense#10489, ##active#10267_in_alt#10485, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_2abda2e4a57b4af688ad025231e4b6e5(v0,v1,v2,v3)
        v3 .= false
        v3[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v3,v2
    end
end)

# block kernel 149
# arguments: ##D_new_new#10296_in_dense#10489 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#10296_in_alt#10517 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#10296_in_alt#10517, D
# reuses kernel_cff8081385a0416a892cd4371b90ab63

glam_alloc_1(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Vector{Float64}(undef, d1 * d2)), d2), d1))
const GLAM_POOL_1 = glam_pool(typeof(glam_alloc_1(1, 1)))
glam_alloc_2() = Finch.Tensor(Finch.ElementLevel(true, Vector{Bool}(undef, 1)))
const GLAM_POOL_2 = glam_pool(typeof(glam_alloc_2()))
glam_alloc_3() = Finch.Tensor(Finch.ElementLevel(false, Vector{Bool}(undef, 1)))
const GLAM_POOL_3 = glam_pool(typeof(glam_alloc_3()))
glam_alloc_4() = Finch.Tensor(Finch.ElementLevel(0.0, Vector{Float64}(undef, 1)))
const GLAM_POOL_4 = glam_pool(typeof(glam_alloc_4()))
glam_alloc_5() = Finch.Tensor(Finch.ElementLevel(Inf, Vector{Float64}(undef, 1)))
const GLAM_POOL_5 = glam_pool(typeof(glam_alloc_5()))
glam_alloc_6() = Finch.Tensor(Finch.ElementLevel(0, Vector{Int64}(undef, 1)))
const GLAM_POOL_6 = glam_pool(typeof(glam_alloc_6()))
glam_alloc_7(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), d1 * d2)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), zeros(Bool, d1 * d2), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_7 = glam_pool(typeof(glam_alloc_7(1, 1)))
glam_alloc_8(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), 0)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_8 = glam_pool(typeof(glam_alloc_8(1, 1)))

function multi_source_sssp(G, S)
    local nS0, nG0, D_new, D, _ok_10258, _condition_10259, __ok_10258_local_10542, _delta_10226, _start_10227, __start_10227_local_10559, _init_arg_10229, _init_arg_10230, _D_bucket_10228, _ok_10237, _condition_10257, __delta_10226_local_10617, __ok_10237_local_10620, _D_reached_10242, _bucket_10238, _remaining_10239, _condition_10245, _init_arg_10270, _init_arg_10271, _active_10261, __active_10261_nnz_count_10308, _init_arg_10274, _init_arg_10275, __D_reached_10242_new_10268, ___D_reached_10242_new_10268_nnz_count_10325, _init_arg_10305, _init_arg_10306, __active_10261_alt_10304, _init_arg_10322, _init_arg_10323, ___D_reached_10242_new_10268_alt_10321, _G_stored_10332, _G_stored_10345, _lo_10240, _hi_10241, __D_bucket_10228_prev_10260, _changed_10269, __active_10261_in_dense_10307, ___D_reached_10242_new_10268_in_dense_10324, __lo_10240_local_10734, __hi_10241_local_10737, ___active_10261_nnz_count_10308_local_10740, ___D_reached_10242_new_10268_size_10327, ___D_reached_10242_new_10268_size_10328, __active_10261_stored_10329, __active_10261_stored_10330, _G_size_10331, ___D_reached_10242_new_10268_est_10333, ___D_reached_10242_new_10268_use_dense_10326, ____D_reached_10242_new_10268_nnz_count_10325_local_10884, ___D_reached_10242_new_10268_stored_10334, ___D_reached_10242_new_10268_stored_10335, ___D_reached_10242_new_10268_size_10336, ___D_reached_10242_new_10268_size_10337, ___D_reached_10242_new_10268_to_sparse_10338, ___D_reached_10242_new_10268_size_10340, ___D_reached_10242_new_10268_size_10341, ___active_10261_alt_10304_size_10342, ___active_10261_alt_10304_stored_10343, _G_size_10344, ___D_reached_10242_new_10268_est_10346, ___D_reached_10242_new_10268_use_dense_10339, ____D_reached_10242_new_10268_nnz_count_10325_local_11185, ___D_reached_10242_new_10268_stored_10347, ___D_reached_10242_new_10268_stored_10348, ___D_reached_10242_new_10268_size_10349, ___D_reached_10242_new_10268_size_10350, ___D_reached_10242_new_10268_to_sparse_10351, __active_10261_size_10310, __active_10261_size_10311, ___D_reached_10242_new_10268_stored_10312, ___D_reached_10242_new_10268_stored_10313, __active_10261_est_10314, __active_10261_use_dense_10309, __lo_10240_local_11625, __hi_10241_local_11628, ___active_10261_nnz_count_10308_local_11631, __active_10261_stored_10315, __active_10261_stored_10316, __active_10261_size_10317, __active_10261_size_10318, __active_10261_to_sparse_10319, __lo_10240_local_11682, __hi_10241_local_11685, __lo_10240_local_11896, __hi_10241_local_11899, ___active_10261_nnz_count_10308_local_11902, __lo_10240_local_11953, __hi_10241_local_11956, __lo_10240_local_12115, __hi_10241_local_12118, __changed_10269_local_12121, __lo_10240_local_12176, __hi_10241_local_12179, __changed_10269_local_12182, __active_10261_in_alt_10320, ___D_reached_10242_new_10268_in_alt_10352, ____D_reached_10242_new_10268_nnz_count_10325_local_12253, __bucket_10238_local_12292, __start_10227_local_12295, __delta_10226_local_12298, __remaining_10239_local_12301, _G_L_10231, _G_H_10234, __delta_10226_local_10651, _D_reached_10250, _bucket_10246, _remaining_10247, _condition_10256, _lo_10248, _hi_10249, _active_10263, __D_bucket_10228_prev_10262, __active_10263_nnz_count_10357, __lo_10248_local_12370, __hi_10249_local_12373, ___active_10263_nnz_count_10357_local_12376, _init_arg_10290, _init_arg_10291, __D_reached_10250_new_10284, ___D_reached_10250_new_10284_nnz_count_10374, _changed_10285, _init_arg_10354, _init_arg_10355, __active_10263_alt_10353, __active_10263_in_dense_10356, _init_arg_10371, _init_arg_10372, ___D_reached_10250_new_10284_alt_10370, ___D_reached_10250_new_10284_in_dense_10373, __G_L_10231_stored_10381, __G_L_10231_stored_10394, ___D_reached_10250_new_10284_size_10376, ___D_reached_10250_new_10284_size_10377, __active_10263_stored_10378, __active_10263_stored_10379, __G_L_10231_size_10380, ___D_reached_10250_new_10284_est_10382, ___D_reached_10250_new_10284_use_dense_10375, ____D_reached_10250_new_10284_nnz_count_10374_local_12670, ___D_reached_10250_new_10284_stored_10383, ___D_reached_10250_new_10284_stored_10384, ___D_reached_10250_new_10284_size_10385, ___D_reached_10250_new_10284_size_10386, ___D_reached_10250_new_10284_to_sparse_10387, ___D_reached_10250_new_10284_size_10389, ___D_reached_10250_new_10284_size_10390, ___active_10263_alt_10353_size_10391, ___active_10263_alt_10353_stored_10392, __G_L_10231_size_10393, ___D_reached_10250_new_10284_est_10395, ___D_reached_10250_new_10284_use_dense_10388, ____D_reached_10250_new_10284_nnz_count_10374_local_13019, ___D_reached_10250_new_10284_stored_10396, ___D_reached_10250_new_10284_stored_10397, ___D_reached_10250_new_10284_size_10398, ___D_reached_10250_new_10284_size_10399, ___D_reached_10250_new_10284_to_sparse_10400, __active_10263_size_10359, __active_10263_size_10360, ___D_reached_10250_new_10284_stored_10361, ___D_reached_10250_new_10284_stored_10362, __active_10263_est_10363, __active_10263_use_dense_10358, __lo_10248_local_13531, __hi_10249_local_13534, ___active_10263_nnz_count_10357_local_13537, __active_10263_stored_10364, __active_10263_stored_10365, __active_10263_size_10366, __active_10263_size_10367, __active_10263_to_sparse_10368, __lo_10248_local_13596, __hi_10249_local_13599, __lo_10248_local_13842, __hi_10249_local_13845, ___active_10263_nnz_count_10357_local_13848, __lo_10248_local_13907, __hi_10249_local_13910, __lo_10248_local_14093, __hi_10249_local_14096, __changed_10285_local_14099, __lo_10248_local_14162, __hi_10249_local_14165, __changed_10285_local_14168, __active_10263_in_alt_10369, ___D_reached_10250_new_10284_in_alt_10401, __lo_10248_local_14233, __hi_10249_local_14236, _init_arg_10292, _init_arg_10293, __D_bucket_10228_prev_10264, _active_10265, __active_10265_nnz_count_10454, _D_reached_heavy_10253, __bucket_10246_local_14328, __start_10227_local_14331, __delta_10226_local_14334, __remaining_10247_local_14337, _init_arg_10282, _init_arg_10283, __D_reached_10250_new_10276, ___D_reached_10250_new_10276_nnz_count_10422, _init_arg_10451, _init_arg_10452, __active_10265_alt_10450, __active_10265_in_dense_10453, _init_arg_10403, _init_arg_10404, __active_10263_alt_10402, _init_arg_10419, _init_arg_10420, ___D_reached_10250_new_10276_alt_10418, __G_L_10231_stored_10429, __G_L_10231_stored_10442, _changed_10277, __active_10263_in_dense_10405, ___D_reached_10250_new_10276_in_dense_10421, __lo_10248_local_14452, __hi_10249_local_14455, ___active_10263_nnz_count_10357_local_14458, ___D_reached_10250_new_10276_size_10424, ___D_reached_10250_new_10276_size_10425, __active_10263_stored_10426, __active_10263_stored_10427, __G_L_10231_size_10428, ___D_reached_10250_new_10276_est_10430, ___D_reached_10250_new_10276_use_dense_10423, ____D_reached_10250_new_10276_nnz_count_10422_local_14662, ___D_reached_10250_new_10276_stored_10431, ___D_reached_10250_new_10276_stored_10432, ___D_reached_10250_new_10276_size_10433, ___D_reached_10250_new_10276_size_10434, ___D_reached_10250_new_10276_to_sparse_10435, ___D_reached_10250_new_10276_size_10437, ___D_reached_10250_new_10276_size_10438, ___active_10263_alt_10402_size_10439, ___active_10263_alt_10402_stored_10440, __G_L_10231_size_10441, ___D_reached_10250_new_10276_est_10443, ___D_reached_10250_new_10276_use_dense_10436, ____D_reached_10250_new_10276_nnz_count_10422_local_15059, ___D_reached_10250_new_10276_stored_10444, ___D_reached_10250_new_10276_stored_10445, ___D_reached_10250_new_10276_size_10446, ___D_reached_10250_new_10276_size_10447, ___D_reached_10250_new_10276_to_sparse_10448, __active_10263_size_10407, __active_10263_size_10408, ___D_reached_10250_new_10276_stored_10409, ___D_reached_10250_new_10276_stored_10410, __active_10263_est_10411, __active_10263_use_dense_10406, __lo_10248_local_15643, __hi_10249_local_15646, ___active_10263_nnz_count_10357_local_15649, __active_10263_stored_10412, __active_10263_stored_10413, __active_10263_size_10414, __active_10263_size_10415, __active_10263_to_sparse_10416, __lo_10248_local_15716, __hi_10249_local_15719, __lo_10248_local_15994, __hi_10249_local_15997, ___active_10263_nnz_count_10357_local_16000, __lo_10248_local_16067, __hi_10249_local_16070, __lo_10248_local_16277, __hi_10249_local_16280, __changed_10277_local_16283, __lo_10248_local_16354, __hi_10249_local_16357, __changed_10277_local_16360, __active_10263_in_alt_10417, ___D_reached_10250_new_10276_in_alt_10449, ____D_reached_10250_new_10276_nnz_count_10422_local_16471, __lo_10248_local_16530, __hi_10249_local_16533, __active_10265_size_10456, __active_10265_size_10457, __D_bucket_10228_stored_10458, __D_bucket_10228_stored_10459, __active_10265_est_10460, __active_10265_use_dense_10455, ___active_10265_nnz_count_10454_local_16652, __active_10265_stored_10461, __active_10265_stored_10462, __active_10265_size_10463, __active_10265_size_10464, __active_10265_to_sparse_10465, __bucket_10246_local_17061, __start_10227_local_17064, __delta_10226_local_17067, __remaining_10247_local_17070, __active_10265_in_alt_10466, _active_10267, _D_prev_10266, __active_10267_nnz_count_10471, ___active_10267_nnz_count_10471_local_10588, _init_arg_10302, _init_arg_10303, _D_new_new_10296, __D_new_new_10296_nnz_count_10490, _changed_10297, _init_arg_10468, _init_arg_10469, __active_10267_alt_10467, __active_10267_in_dense_10470, _init_arg_10487, _init_arg_10488, __D_new_new_10296_alt_10486, __D_new_new_10296_in_dense_10489, _G_stored_10497, _G_stored_10510, __D_new_new_10296_size_10492, __D_new_new_10296_size_10493, __active_10267_stored_10494, __active_10267_stored_10495, _G_size_10496, __D_new_new_10296_est_10498, __D_new_new_10296_use_dense_10491, ___D_new_new_10296_nnz_count_10490_local_17252, __D_new_new_10296_stored_10499, __D_new_new_10296_stored_10500, __D_new_new_10296_size_10501, __D_new_new_10296_size_10502, __D_new_new_10296_to_sparse_10503, __D_new_new_10296_size_10505, __D_new_new_10296_size_10506, ___active_10267_alt_10467_size_10507, ___active_10267_alt_10467_stored_10508, _G_size_10509, __D_new_new_10296_est_10511, __D_new_new_10296_use_dense_10504, ___D_new_new_10296_nnz_count_10490_local_17493, __D_new_new_10296_stored_10512, __D_new_new_10296_stored_10513, __D_new_new_10296_size_10514, __D_new_new_10296_size_10515, __D_new_new_10296_to_sparse_10516, __active_10267_size_10473, __active_10267_size_10474, _D_stored_10475, _D_stored_10476, __D_new_new_10296_stored_10477, __D_new_new_10296_stored_10478, __active_10267_est_10479, __active_10267_use_dense_10472, ___active_10267_nnz_count_10471_local_17847, __active_10267_stored_10480, __active_10267_stored_10481, __active_10267_size_10482, __active_10267_size_10483, __active_10267_to_sparse_10484, ___active_10267_nnz_count_10471_local_18060, __changed_10297_local_18227, __changed_10297_local_18272, __active_10267_in_alt_10485, __D_new_new_10296_in_alt_10517
    glam_args = (G, S, )
    nS0 = glam_size(S, 0)
    nG0 = glam_size(G, 0)
    D_new = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(nS0[]) * Int(nG0[]))), Int(nG0[])), Int(nS0[])))
    nG0 = glam_release!(nG0, glam_args)
    nS0 = glam_release!(nS0, glam_args)
    D = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(S, 0), finch_size(S, 1), ))
    _ok_10258 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _condition_10259 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    __ok_10258_local_10542 = Finch.Scalar{true, Bool}(true)
    (_condition_10259, D, D_new, G, ) = kernel_58f4d183eaa74b1ebd54353088d24d6b(S, G, D_new, D, _ok_10258, _condition_10259, __ok_10258_local_10542, finch_size(S, 0), finch_size(S, 1), finch_size(G, 0), finch_size(G, 1))
    __ok_10258_local_10542 = glam_release!(__ok_10258_local_10542, glam_args)
    _ok_10258 = glam_release!(_ok_10258, glam_args)
    if _condition_10259[]
        _condition_10259 = glam_release!(_condition_10259, glam_args)
        _delta_10226 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _start_10227 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
        __start_10227_local_10559 = Finch.Scalar{Inf, Float64}(Inf)
        (_delta_10226, _start_10227, D, G, ) = kernel_ca501776a30a417cb85bc96ea44bddf2(D, G, _delta_10226, _start_10227, __start_10227_local_10559, finch_size(D, 0), finch_size(D, 1))
        __start_10227_local_10559 = glam_release!(__start_10227_local_10559, glam_args)
        D_new = glam_release!(D_new, glam_args)
        _init_arg_10229 = glam_size(D, 0)
        _init_arg_10230 = glam_size(D, 1)
        _D_bucket_10228 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_10229[]) * Int(_init_arg_10230[]))), Int(_init_arg_10230[])), Int(_init_arg_10229[])))
        _ok_10237 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _condition_10257 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        __delta_10226_local_10617 = Finch.Scalar{0.0, Float64}(0.0)
        __ok_10237_local_10620 = Finch.Scalar{true, Bool}(true)
        (_D_bucket_10228, _condition_10257, _delta_10226, _init_arg_10229, _init_arg_10230, _start_10227, D, G, ) = kernel_a35ff0cae7d14f6398f0d7a6523ac499(G, _delta_10226, _D_bucket_10228, _init_arg_10229, _init_arg_10230, _start_10227, D, _ok_10237, _condition_10257, __delta_10226_local_10617, __ok_10237_local_10620, finch_size(G, 0), finch_size(G, 1))
        __delta_10226_local_10617 = glam_release!(__delta_10226_local_10617, glam_args)
        __ok_10237_local_10620 = glam_release!(__ok_10237_local_10620, glam_args)
        _ok_10237 = glam_release!(_ok_10237, glam_args)
        if _condition_10257[]
            _condition_10257 = glam_release!(_condition_10257, glam_args)
            _D_reached_10242 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_10229[]) * Int(_init_arg_10230[]))), Int(_init_arg_10230[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_10229[]) + 1)), zeros(Bool, Int(_init_arg_10229[]) * Int(_init_arg_10230[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_10229[])))
            _init_arg_10229 = glam_release!(_init_arg_10229, glam_args)
            _init_arg_10230 = glam_release!(_init_arg_10230, glam_args)
            _bucket_10238 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _remaining_10239 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _condition_10245 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_D_bucket_10228, _D_reached_10242, _bucket_10238, _condition_10245, _delta_10226, _start_10227, D, G, ) = kernel_8133ab5df4b84aeabed56364f9576cde(_D_bucket_10228, _D_reached_10242, _delta_10226, _start_10227, D, G, _bucket_10238, _remaining_10239, _condition_10245)
            _remaining_10239 = glam_release!(_remaining_10239, glam_args)
            _init_arg_10270 = glam_size(_D_bucket_10228, 0)
            _init_arg_10271 = glam_size(_D_bucket_10228, 1)
            _D_bucket_10228 = glam_release!(_D_bucket_10228, glam_args)
            _active_10261 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_10270[]) * Int(_init_arg_10271[]))), Int(_init_arg_10271[])), Int(_init_arg_10270[])))
            _init_arg_10270 = glam_release!(_init_arg_10270, glam_args)
            _init_arg_10271 = glam_release!(_init_arg_10271, glam_args)
            __active_10261_nnz_count_10308 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
            __active_10261_nnz_count_10308 = glam_release!(__active_10261_nnz_count_10308, glam_args)
            _init_arg_10274 = glam_size(_D_reached_10242, 0)
            _init_arg_10275 = glam_size(_D_reached_10242, 1)
            _D_reached_10242 = glam_release!(_D_reached_10242, glam_args)
            __D_reached_10242_new_10268 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_10274[]) * Int(_init_arg_10275[]))), Int(_init_arg_10275[])), Int(_init_arg_10274[])))
            _init_arg_10274 = glam_release!(_init_arg_10274, glam_args)
            _init_arg_10275 = glam_release!(_init_arg_10275, glam_args)
            ___D_reached_10242_new_10268_nnz_count_10325 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
            _init_arg_10305 = glam_size(_active_10261, 0)
            _init_arg_10306 = glam_size(_active_10261, 1)
            _active_10261 = glam_release!(_active_10261, glam_args)
            __active_10261_alt_10304 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_10305[]) * Int(_init_arg_10306[]))), Int(_init_arg_10306[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_10305[]) + 1)), zeros(Bool, Int(_init_arg_10305[]) * Int(_init_arg_10306[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_10305[])))
            _init_arg_10305 = glam_release!(_init_arg_10305, glam_args)
            _init_arg_10306 = glam_release!(_init_arg_10306, glam_args)
            _init_arg_10322 = glam_size(__D_reached_10242_new_10268, 0)
            _init_arg_10323 = glam_size(__D_reached_10242_new_10268, 1)
            ___D_reached_10242_new_10268_alt_10321 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_10322[]) * Int(_init_arg_10323[]))), Int(_init_arg_10323[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_10322[]) + 1)), zeros(Bool, Int(_init_arg_10322[]) * Int(_init_arg_10323[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_10322[])))
            _init_arg_10322 = glam_release!(_init_arg_10322, glam_args)
            _init_arg_10323 = glam_release!(_init_arg_10323, glam_args)
            _G_stored_10332 = glam_dimension_size(G, 1)
            _G_stored_10345 = glam_dimension_size(G, 1)
            while _condition_10245[]
                _condition_10245 = glam_release!(_condition_10245, glam_args)
                _lo_10240 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_10241 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _active_10261 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                __D_bucket_10228_prev_10260 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                _changed_10269 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __active_10261_in_dense_10307 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                ___D_reached_10242_new_10268_in_dense_10324 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __active_10261_nnz_count_10308 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                __lo_10240_local_10734 = Finch.Scalar{0.0, Float64}(0.0)
                __hi_10241_local_10737 = Finch.Scalar{0.0, Float64}(0.0)
                ___active_10261_nnz_count_10308_local_10740 = Finch.Scalar{0, Int64}(0)
                (___D_reached_10242_new_10268_alt_10321, ___D_reached_10242_new_10268_in_dense_10324, __D_bucket_10228_prev_10260, __D_reached_10242_new_10268, __active_10261_alt_10304, __active_10261_in_dense_10307, _G_stored_10332, _G_stored_10345, _active_10261, _bucket_10238, _changed_10269, _delta_10226, _hi_10241, _lo_10240, _start_10227, D, G, __active_10261_nnz_count_10308, ) = kernel_61a9d71266b843c481b88c47770fb5e7(_start_10227, _bucket_10238, _delta_10226, D, ___D_reached_10242_new_10268_alt_10321, __D_reached_10242_new_10268, __active_10261_alt_10304, _G_stored_10332, _G_stored_10345, G, _lo_10240, _hi_10241, _active_10261, __D_bucket_10228_prev_10260, _changed_10269, __active_10261_in_dense_10307, ___D_reached_10242_new_10268_in_dense_10324, __active_10261_nnz_count_10308, __lo_10240_local_10734, __hi_10241_local_10737, ___active_10261_nnz_count_10308_local_10740, finch_size(D, 0), finch_size(D, 1))
                ___active_10261_nnz_count_10308_local_10740 = glam_release!(___active_10261_nnz_count_10308_local_10740, glam_args)
                __hi_10241_local_10737 = glam_release!(__hi_10241_local_10737, glam_args)
                __lo_10240_local_10734 = glam_release!(__lo_10240_local_10734, glam_args)
                while _changed_10269[]
                    _changed_10269 = glam_release!(_changed_10269, glam_args)
                    ___D_reached_10242_new_10268_in_dense_10324 = glam_release!(___D_reached_10242_new_10268_in_dense_10324, glam_args)
                    if __active_10261_in_dense_10307[]
                        __active_10261_in_dense_10307 = glam_release!(__active_10261_in_dense_10307, glam_args)
                        ___D_reached_10242_new_10268_size_10327 = glam_size(__D_reached_10242_new_10268, 0)
                        ___D_reached_10242_new_10268_size_10328 = glam_size(__D_reached_10242_new_10268, 1)
                        __active_10261_stored_10329 = glam_nnz(_active_10261, __active_10261_nnz_count_10308, 0)
                        __active_10261_stored_10330 = glam_nnz(_active_10261, __active_10261_nnz_count_10308, 1)
                        _G_size_10331 = glam_size(G, 0)
                        ___D_reached_10242_new_10268_est_10333 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        ___D_reached_10242_new_10268_use_dense_10326 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___D_reached_10242_new_10268_alt_10321, ___D_reached_10242_new_10268_use_dense_10326, __D_bucket_10228_prev_10260, __D_reached_10242_new_10268, __active_10261_alt_10304, _G_stored_10332, _G_stored_10345, _active_10261, _bucket_10238, _delta_10226, _hi_10241, _lo_10240, _start_10227, D, G, ) = kernel_65e10187d3464d5ab7afa6a98a8ac4a6(__active_10261_stored_10329, __active_10261_stored_10330, _G_size_10331, _G_stored_10332, ___D_reached_10242_new_10268_size_10327, ___D_reached_10242_new_10268_size_10328, ___D_reached_10242_new_10268_alt_10321, __D_bucket_10228_prev_10260, __D_reached_10242_new_10268, __active_10261_alt_10304, _G_stored_10345, _active_10261, _bucket_10238, _delta_10226, _hi_10241, _lo_10240, _start_10227, D, G, ___D_reached_10242_new_10268_est_10333, ___D_reached_10242_new_10268_use_dense_10326)
                        ___D_reached_10242_new_10268_est_10333 = glam_release!(___D_reached_10242_new_10268_est_10333, glam_args)
                        ___D_reached_10242_new_10268_size_10327 = glam_release!(___D_reached_10242_new_10268_size_10327, glam_args)
                        ___D_reached_10242_new_10268_size_10328 = glam_release!(___D_reached_10242_new_10268_size_10328, glam_args)
                        __active_10261_stored_10329 = glam_release!(__active_10261_stored_10329, glam_args)
                        __active_10261_stored_10330 = glam_release!(__active_10261_stored_10330, glam_args)
                        _G_size_10331 = glam_release!(_G_size_10331, glam_args)
                        if ___D_reached_10242_new_10268_use_dense_10326[]
                            ___D_reached_10242_new_10268_nnz_count_10325 = glam_release!(___D_reached_10242_new_10268_nnz_count_10325, glam_args)
                            __D_reached_10242_new_10268 = glam_release!(__D_reached_10242_new_10268, glam_args)
                            __D_reached_10242_new_10268 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_active_10261, 0), finch_size(G, 1), ))
                            ___D_reached_10242_new_10268_nnz_count_10325 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            ____D_reached_10242_new_10268_nnz_count_10325_local_10884 = Finch.Scalar{0, Int64}(0)
                            (___D_reached_10242_new_10268_alt_10321, __D_bucket_10228_prev_10260, __D_reached_10242_new_10268, __active_10261_alt_10304, _G_stored_10332, _G_stored_10345, _active_10261, _bucket_10238, _delta_10226, _hi_10241, _lo_10240, _start_10227, D, G, ___D_reached_10242_new_10268_nnz_count_10325, ) = kernel_a3f011dd8cd14ce780e940f01aefc111(_active_10261, G, ___D_reached_10242_new_10268_alt_10321, __D_bucket_10228_prev_10260, __active_10261_alt_10304, _G_stored_10332, _G_stored_10345, _bucket_10238, _delta_10226, _hi_10241, _lo_10240, _start_10227, D, __D_reached_10242_new_10268, ___D_reached_10242_new_10268_nnz_count_10325, ____D_reached_10242_new_10268_nnz_count_10325_local_10884, finch_size(_active_10261, 0), finch_size(_active_10261, 1), finch_size(G, 1))
                            ____D_reached_10242_new_10268_nnz_count_10325_local_10884 = glam_release!(____D_reached_10242_new_10268_nnz_count_10325_local_10884, glam_args)
                            ___D_reached_10242_new_10268_use_dense_10326 = glam_release!(___D_reached_10242_new_10268_use_dense_10326, glam_args)
                            ___D_reached_10242_new_10268_stored_10334 = glam_nnz(__D_reached_10242_new_10268, ___D_reached_10242_new_10268_nnz_count_10325, 0)
                            ___D_reached_10242_new_10268_stored_10335 = glam_nnz(__D_reached_10242_new_10268, ___D_reached_10242_new_10268_nnz_count_10325, 1)
                            ___D_reached_10242_new_10268_size_10336 = glam_size(__D_reached_10242_new_10268, 0)
                            ___D_reached_10242_new_10268_size_10337 = glam_size(__D_reached_10242_new_10268, 1)
                            ___D_reached_10242_new_10268_use_dense_10326 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            ___D_reached_10242_new_10268_to_sparse_10338 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (___D_reached_10242_new_10268_alt_10321, ___D_reached_10242_new_10268_to_sparse_10338, ___D_reached_10242_new_10268_use_dense_10326, __D_bucket_10228_prev_10260, __D_reached_10242_new_10268, __active_10261_alt_10304, _G_stored_10332, _G_stored_10345, _active_10261, _bucket_10238, _delta_10226, _hi_10241, _lo_10240, _start_10227, D, G, ) = kernel_1b4278dec4eb46058f61ee224585e0a0(___D_reached_10242_new_10268_stored_10334, ___D_reached_10242_new_10268_stored_10335, ___D_reached_10242_new_10268_size_10336, ___D_reached_10242_new_10268_size_10337, ___D_reached_10242_new_10268_alt_10321, __D_bucket_10228_prev_10260, __D_reached_10242_new_10268, __active_10261_alt_10304, _G_stored_10332, _G_stored_10345, _active_10261, _bucket_10238, _delta_10226, _hi_10241, _lo_10240, _start_10227, D, G, ___D_reached_10242_new_10268_use_dense_10326, ___D_reached_10242_new_10268_to_sparse_10338)
                            ___D_reached_10242_new_10268_size_10336 = glam_release!(___D_reached_10242_new_10268_size_10336, glam_args)
                            ___D_reached_10242_new_10268_size_10337 = glam_release!(___D_reached_10242_new_10268_size_10337, glam_args)
                            ___D_reached_10242_new_10268_stored_10334 = glam_release!(___D_reached_10242_new_10268_stored_10334, glam_args)
                            ___D_reached_10242_new_10268_stored_10335 = glam_release!(___D_reached_10242_new_10268_stored_10335, glam_args)
                            if ___D_reached_10242_new_10268_to_sparse_10338[]
                                ___D_reached_10242_new_10268_to_sparse_10338 = glam_release!(___D_reached_10242_new_10268_to_sparse_10338, glam_args)
                                ___D_reached_10242_new_10268_alt_10321 = glam_release!(___D_reached_10242_new_10268_alt_10321, glam_args)
                                ___D_reached_10242_new_10268_alt_10321 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_reached_10242_new_10268, 0), finch_size(__D_reached_10242_new_10268, 1), ))
                                (___D_reached_10242_new_10268_alt_10321, ___D_reached_10242_new_10268_use_dense_10326, __D_bucket_10228_prev_10260, __D_reached_10242_new_10268, __active_10261_alt_10304, _G_stored_10332, _G_stored_10345, _active_10261, _bucket_10238, _delta_10226, _hi_10241, _lo_10240, _start_10227, D, G, ) = kernel_9f3e1d5d3fd84a5ea380c6550d520a97(__D_reached_10242_new_10268, ___D_reached_10242_new_10268_use_dense_10326, __D_bucket_10228_prev_10260, __active_10261_alt_10304, _G_stored_10332, _G_stored_10345, _active_10261, _bucket_10238, _delta_10226, _hi_10241, _lo_10240, _start_10227, D, G, ___D_reached_10242_new_10268_alt_10321, finch_size(__D_reached_10242_new_10268, 0), finch_size(__D_reached_10242_new_10268, 1))
                            else
                                ___D_reached_10242_new_10268_to_sparse_10338 = glam_release!(___D_reached_10242_new_10268_to_sparse_10338, glam_args)
                            end
                        else
                            ___D_reached_10242_new_10268_alt_10321 = glam_release!(___D_reached_10242_new_10268_alt_10321, glam_args)
                            ___D_reached_10242_new_10268_alt_10321 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_10261, 0), finch_size(G, 1), ))
                            (___D_reached_10242_new_10268_alt_10321, ___D_reached_10242_new_10268_use_dense_10326, __D_bucket_10228_prev_10260, __D_reached_10242_new_10268, __active_10261_alt_10304, _G_stored_10332, _G_stored_10345, _active_10261, _bucket_10238, _delta_10226, _hi_10241, _lo_10240, _start_10227, D, G, ) = kernel_71d2167d07064256b0e26235f2df3dd7(_active_10261, G, ___D_reached_10242_new_10268_use_dense_10326, __D_bucket_10228_prev_10260, __D_reached_10242_new_10268, __active_10261_alt_10304, _G_stored_10332, _G_stored_10345, _bucket_10238, _delta_10226, _hi_10241, _lo_10240, _start_10227, D, ___D_reached_10242_new_10268_alt_10321, finch_size(_active_10261, 0), finch_size(_active_10261, 1), finch_size(G, 1))
                        end
                        ___D_reached_10242_new_10268_in_dense_10324 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___D_reached_10242_new_10268_alt_10321, ___D_reached_10242_new_10268_in_dense_10324, __D_bucket_10228_prev_10260, __D_reached_10242_new_10268, __active_10261_alt_10304, _G_stored_10332, _G_stored_10345, _active_10261, _bucket_10238, _delta_10226, _hi_10241, _lo_10240, _start_10227, D, G, ) = kernel_44e144976b6f4d44a2245120da60655a(___D_reached_10242_new_10268_use_dense_10326, ___D_reached_10242_new_10268_alt_10321, __D_bucket_10228_prev_10260, __D_reached_10242_new_10268, __active_10261_alt_10304, _G_stored_10332, _G_stored_10345, _active_10261, _bucket_10238, _delta_10226, _hi_10241, _lo_10240, _start_10227, D, G, ___D_reached_10242_new_10268_in_dense_10324)
                        ___D_reached_10242_new_10268_use_dense_10326 = glam_release!(___D_reached_10242_new_10268_use_dense_10326, glam_args)
                    else
                        __active_10261_in_dense_10307 = glam_release!(__active_10261_in_dense_10307, glam_args)
                        ___D_reached_10242_new_10268_size_10340 = glam_size(__D_reached_10242_new_10268, 0)
                        ___D_reached_10242_new_10268_size_10341 = glam_size(__D_reached_10242_new_10268, 1)
                        ___active_10261_alt_10304_size_10342 = glam_size(__active_10261_alt_10304, 0)
                        ___active_10261_alt_10304_stored_10343 = glam_dimension_size(__active_10261_alt_10304, 1)
                        _G_size_10344 = glam_size(G, 0)
                        ___D_reached_10242_new_10268_est_10346 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        ___D_reached_10242_new_10268_use_dense_10339 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___D_reached_10242_new_10268_alt_10321, ___D_reached_10242_new_10268_use_dense_10339, __D_bucket_10228_prev_10260, __D_reached_10242_new_10268, __active_10261_alt_10304, _G_stored_10332, _G_stored_10345, _active_10261, _bucket_10238, _delta_10226, _hi_10241, _lo_10240, _start_10227, D, G, ) = kernel_beaebe4393e6410fa2291517ce386aa3(___active_10261_alt_10304_size_10342, ___active_10261_alt_10304_stored_10343, _G_size_10344, _G_stored_10345, ___D_reached_10242_new_10268_size_10340, ___D_reached_10242_new_10268_size_10341, ___D_reached_10242_new_10268_alt_10321, __D_bucket_10228_prev_10260, __D_reached_10242_new_10268, __active_10261_alt_10304, _G_stored_10332, _active_10261, _bucket_10238, _delta_10226, _hi_10241, _lo_10240, _start_10227, D, G, ___D_reached_10242_new_10268_est_10346, ___D_reached_10242_new_10268_use_dense_10339)
                        ___D_reached_10242_new_10268_est_10346 = glam_release!(___D_reached_10242_new_10268_est_10346, glam_args)
                        ___D_reached_10242_new_10268_size_10340 = glam_release!(___D_reached_10242_new_10268_size_10340, glam_args)
                        ___D_reached_10242_new_10268_size_10341 = glam_release!(___D_reached_10242_new_10268_size_10341, glam_args)
                        ___active_10261_alt_10304_size_10342 = glam_release!(___active_10261_alt_10304_size_10342, glam_args)
                        ___active_10261_alt_10304_stored_10343 = glam_release!(___active_10261_alt_10304_stored_10343, glam_args)
                        _G_size_10344 = glam_release!(_G_size_10344, glam_args)
                        if ___D_reached_10242_new_10268_use_dense_10339[]
                            ___D_reached_10242_new_10268_nnz_count_10325 = glam_release!(___D_reached_10242_new_10268_nnz_count_10325, glam_args)
                            __D_reached_10242_new_10268 = glam_release!(__D_reached_10242_new_10268, glam_args)
                            __D_reached_10242_new_10268 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_10261_alt_10304, 0), finch_size(G, 1), ))
                            ___D_reached_10242_new_10268_nnz_count_10325 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            ____D_reached_10242_new_10268_nnz_count_10325_local_11185 = Finch.Scalar{0, Int64}(0)
                            (___D_reached_10242_new_10268_alt_10321, __D_bucket_10228_prev_10260, __D_reached_10242_new_10268, __active_10261_alt_10304, _G_stored_10332, _G_stored_10345, _active_10261, _bucket_10238, _delta_10226, _hi_10241, _lo_10240, _start_10227, D, G, ___D_reached_10242_new_10268_nnz_count_10325, ) = kernel_3cc59d3356f74e9b941d88248c0a0b11(__active_10261_alt_10304, G, ___D_reached_10242_new_10268_alt_10321, __D_bucket_10228_prev_10260, _G_stored_10332, _G_stored_10345, _active_10261, _bucket_10238, _delta_10226, _hi_10241, _lo_10240, _start_10227, D, __D_reached_10242_new_10268, ___D_reached_10242_new_10268_nnz_count_10325, ____D_reached_10242_new_10268_nnz_count_10325_local_11185, finch_size(__active_10261_alt_10304, 0), finch_size(__active_10261_alt_10304, 1), finch_size(G, 1))
                            ____D_reached_10242_new_10268_nnz_count_10325_local_11185 = glam_release!(____D_reached_10242_new_10268_nnz_count_10325_local_11185, glam_args)
                            ___D_reached_10242_new_10268_use_dense_10339 = glam_release!(___D_reached_10242_new_10268_use_dense_10339, glam_args)
                            ___D_reached_10242_new_10268_stored_10347 = glam_nnz(__D_reached_10242_new_10268, ___D_reached_10242_new_10268_nnz_count_10325, 0)
                            ___D_reached_10242_new_10268_stored_10348 = glam_nnz(__D_reached_10242_new_10268, ___D_reached_10242_new_10268_nnz_count_10325, 1)
                            ___D_reached_10242_new_10268_size_10349 = glam_size(__D_reached_10242_new_10268, 0)
                            ___D_reached_10242_new_10268_size_10350 = glam_size(__D_reached_10242_new_10268, 1)
                            ___D_reached_10242_new_10268_use_dense_10339 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            ___D_reached_10242_new_10268_to_sparse_10351 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (___D_reached_10242_new_10268_alt_10321, ___D_reached_10242_new_10268_to_sparse_10351, ___D_reached_10242_new_10268_use_dense_10339, __D_bucket_10228_prev_10260, __D_reached_10242_new_10268, __active_10261_alt_10304, _G_stored_10332, _G_stored_10345, _active_10261, _bucket_10238, _delta_10226, _hi_10241, _lo_10240, _start_10227, D, G, ) = kernel_1b4278dec4eb46058f61ee224585e0a0(___D_reached_10242_new_10268_stored_10347, ___D_reached_10242_new_10268_stored_10348, ___D_reached_10242_new_10268_size_10349, ___D_reached_10242_new_10268_size_10350, ___D_reached_10242_new_10268_alt_10321, __D_bucket_10228_prev_10260, __D_reached_10242_new_10268, __active_10261_alt_10304, _G_stored_10332, _G_stored_10345, _active_10261, _bucket_10238, _delta_10226, _hi_10241, _lo_10240, _start_10227, D, G, ___D_reached_10242_new_10268_use_dense_10339, ___D_reached_10242_new_10268_to_sparse_10351)
                            ___D_reached_10242_new_10268_size_10349 = glam_release!(___D_reached_10242_new_10268_size_10349, glam_args)
                            ___D_reached_10242_new_10268_size_10350 = glam_release!(___D_reached_10242_new_10268_size_10350, glam_args)
                            ___D_reached_10242_new_10268_stored_10347 = glam_release!(___D_reached_10242_new_10268_stored_10347, glam_args)
                            ___D_reached_10242_new_10268_stored_10348 = glam_release!(___D_reached_10242_new_10268_stored_10348, glam_args)
                            if ___D_reached_10242_new_10268_to_sparse_10351[]
                                ___D_reached_10242_new_10268_to_sparse_10351 = glam_release!(___D_reached_10242_new_10268_to_sparse_10351, glam_args)
                                ___D_reached_10242_new_10268_alt_10321 = glam_release!(___D_reached_10242_new_10268_alt_10321, glam_args)
                                ___D_reached_10242_new_10268_alt_10321 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_reached_10242_new_10268, 0), finch_size(__D_reached_10242_new_10268, 1), ))
                                (___D_reached_10242_new_10268_alt_10321, ___D_reached_10242_new_10268_use_dense_10339, __D_bucket_10228_prev_10260, __D_reached_10242_new_10268, __active_10261_alt_10304, _G_stored_10332, _G_stored_10345, _active_10261, _bucket_10238, _delta_10226, _hi_10241, _lo_10240, _start_10227, D, G, ) = kernel_9f3e1d5d3fd84a5ea380c6550d520a97(__D_reached_10242_new_10268, ___D_reached_10242_new_10268_use_dense_10339, __D_bucket_10228_prev_10260, __active_10261_alt_10304, _G_stored_10332, _G_stored_10345, _active_10261, _bucket_10238, _delta_10226, _hi_10241, _lo_10240, _start_10227, D, G, ___D_reached_10242_new_10268_alt_10321, finch_size(__D_reached_10242_new_10268, 0), finch_size(__D_reached_10242_new_10268, 1))
                            else
                                ___D_reached_10242_new_10268_to_sparse_10351 = glam_release!(___D_reached_10242_new_10268_to_sparse_10351, glam_args)
                            end
                        else
                            ___D_reached_10242_new_10268_alt_10321 = glam_release!(___D_reached_10242_new_10268_alt_10321, glam_args)
                            ___D_reached_10242_new_10268_alt_10321 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__active_10261_alt_10304, 0), finch_size(G, 1), ))
                            (___D_reached_10242_new_10268_alt_10321, ___D_reached_10242_new_10268_use_dense_10339, __D_bucket_10228_prev_10260, __D_reached_10242_new_10268, __active_10261_alt_10304, _G_stored_10332, _G_stored_10345, _active_10261, _bucket_10238, _delta_10226, _hi_10241, _lo_10240, _start_10227, D, G, ) = kernel_9b971b2a9ea04255ad3de2cae6fdf773(__active_10261_alt_10304, G, ___D_reached_10242_new_10268_use_dense_10339, __D_bucket_10228_prev_10260, __D_reached_10242_new_10268, _G_stored_10332, _G_stored_10345, _active_10261, _bucket_10238, _delta_10226, _hi_10241, _lo_10240, _start_10227, D, ___D_reached_10242_new_10268_alt_10321, finch_size(__active_10261_alt_10304, 0), finch_size(__active_10261_alt_10304, 1), finch_size(G, 1))
                        end
                        ___D_reached_10242_new_10268_in_dense_10324 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___D_reached_10242_new_10268_alt_10321, ___D_reached_10242_new_10268_in_dense_10324, __D_bucket_10228_prev_10260, __D_reached_10242_new_10268, __active_10261_alt_10304, _G_stored_10332, _G_stored_10345, _active_10261, _bucket_10238, _delta_10226, _hi_10241, _lo_10240, _start_10227, D, G, ) = kernel_44e144976b6f4d44a2245120da60655a(___D_reached_10242_new_10268_use_dense_10339, ___D_reached_10242_new_10268_alt_10321, __D_bucket_10228_prev_10260, __D_reached_10242_new_10268, __active_10261_alt_10304, _G_stored_10332, _G_stored_10345, _active_10261, _bucket_10238, _delta_10226, _hi_10241, _lo_10240, _start_10227, D, G, ___D_reached_10242_new_10268_in_dense_10324)
                        ___D_reached_10242_new_10268_use_dense_10339 = glam_release!(___D_reached_10242_new_10268_use_dense_10339, glam_args)
                    end
                    if ___D_reached_10242_new_10268_in_dense_10324[]
                        (___D_reached_10242_new_10268_alt_10321, ___D_reached_10242_new_10268_in_dense_10324, __D_bucket_10228_prev_10260, __D_reached_10242_new_10268, __active_10261_alt_10304, _G_stored_10332, _G_stored_10345, _active_10261, _bucket_10238, _delta_10226, _hi_10241, _lo_10240, _start_10227, D, G, ) = kernel_68336faed83640b986e2868d139055c6(D, __D_reached_10242_new_10268, ___D_reached_10242_new_10268_alt_10321, ___D_reached_10242_new_10268_in_dense_10324, __D_bucket_10228_prev_10260, __active_10261_alt_10304, _G_stored_10332, _G_stored_10345, _active_10261, _bucket_10238, _delta_10226, _hi_10241, _lo_10240, _start_10227, G, finch_size(D, 0), finch_size(D, 1))
                        __active_10261_size_10310 = glam_size(_active_10261, 0)
                        __active_10261_size_10311 = glam_size(_active_10261, 1)
                        ___D_reached_10242_new_10268_stored_10312 = glam_nnz(__D_reached_10242_new_10268, ___D_reached_10242_new_10268_nnz_count_10325, 0)
                        ___D_reached_10242_new_10268_stored_10313 = glam_nnz(__D_reached_10242_new_10268, ___D_reached_10242_new_10268_nnz_count_10325, 1)
                        __active_10261_est_10314 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        __active_10261_use_dense_10309 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___D_reached_10242_new_10268_alt_10321, ___D_reached_10242_new_10268_in_dense_10324, __D_bucket_10228_prev_10260, __D_reached_10242_new_10268, __active_10261_alt_10304, __active_10261_use_dense_10309, _G_stored_10332, _G_stored_10345, _active_10261, _bucket_10238, _delta_10226, _hi_10241, _lo_10240, _start_10227, D, G, ) = kernel_fac451358a0345be8c46da0ab92ad952(___D_reached_10242_new_10268_stored_10312, ___D_reached_10242_new_10268_stored_10313, __active_10261_size_10310, __active_10261_size_10311, ___D_reached_10242_new_10268_alt_10321, ___D_reached_10242_new_10268_in_dense_10324, __D_bucket_10228_prev_10260, __D_reached_10242_new_10268, __active_10261_alt_10304, _G_stored_10332, _G_stored_10345, _active_10261, _bucket_10238, _delta_10226, _hi_10241, _lo_10240, _start_10227, D, G, __active_10261_est_10314, __active_10261_use_dense_10309)
                        ___D_reached_10242_new_10268_stored_10312 = glam_release!(___D_reached_10242_new_10268_stored_10312, glam_args)
                        ___D_reached_10242_new_10268_stored_10313 = glam_release!(___D_reached_10242_new_10268_stored_10313, glam_args)
                        __active_10261_est_10314 = glam_release!(__active_10261_est_10314, glam_args)
                        __active_10261_size_10310 = glam_release!(__active_10261_size_10310, glam_args)
                        __active_10261_size_10311 = glam_release!(__active_10261_size_10311, glam_args)
                        if __active_10261_use_dense_10309[]
                            __active_10261_nnz_count_10308 = glam_release!(__active_10261_nnz_count_10308, glam_args)
                            _active_10261 = glam_release!(_active_10261, glam_args)
                            _active_10261 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__D_reached_10242_new_10268, 0), finch_size(__D_reached_10242_new_10268, 1), ))
                            __active_10261_nnz_count_10308 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            __lo_10240_local_11625 = Finch.Scalar{0.0, Float64}(0.0)
                            __hi_10241_local_11628 = Finch.Scalar{0.0, Float64}(0.0)
                            ___active_10261_nnz_count_10308_local_11631 = Finch.Scalar{0, Int64}(0)
                            (___D_reached_10242_new_10268_alt_10321, ___D_reached_10242_new_10268_in_dense_10324, __D_bucket_10228_prev_10260, __D_reached_10242_new_10268, __active_10261_alt_10304, _G_stored_10332, _G_stored_10345, _active_10261, _bucket_10238, _delta_10226, _hi_10241, _lo_10240, _start_10227, D, G, __active_10261_nnz_count_10308, ) = kernel_030a1aa99e204679ade39e17341c3f65(__D_reached_10242_new_10268, __D_bucket_10228_prev_10260, D, _lo_10240, _hi_10241, ___D_reached_10242_new_10268_alt_10321, ___D_reached_10242_new_10268_in_dense_10324, __active_10261_alt_10304, _G_stored_10332, _G_stored_10345, _bucket_10238, _delta_10226, _start_10227, G, _active_10261, __active_10261_nnz_count_10308, __lo_10240_local_11625, __hi_10241_local_11628, ___active_10261_nnz_count_10308_local_11631, finch_size(__D_reached_10242_new_10268, 0), finch_size(__D_reached_10242_new_10268, 1))
                            ___active_10261_nnz_count_10308_local_11631 = glam_release!(___active_10261_nnz_count_10308_local_11631, glam_args)
                            __active_10261_use_dense_10309 = glam_release!(__active_10261_use_dense_10309, glam_args)
                            __hi_10241_local_11628 = glam_release!(__hi_10241_local_11628, glam_args)
                            __lo_10240_local_11625 = glam_release!(__lo_10240_local_11625, glam_args)
                            __active_10261_stored_10315 = glam_nnz(_active_10261, __active_10261_nnz_count_10308, 0)
                            __active_10261_stored_10316 = glam_nnz(_active_10261, __active_10261_nnz_count_10308, 1)
                            __active_10261_size_10317 = glam_size(_active_10261, 0)
                            __active_10261_size_10318 = glam_size(_active_10261, 1)
                            __active_10261_use_dense_10309 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            __active_10261_to_sparse_10319 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (___D_reached_10242_new_10268_alt_10321, ___D_reached_10242_new_10268_in_dense_10324, __D_bucket_10228_prev_10260, __D_reached_10242_new_10268, __active_10261_alt_10304, __active_10261_to_sparse_10319, __active_10261_use_dense_10309, _G_stored_10332, _G_stored_10345, _active_10261, _bucket_10238, _delta_10226, _hi_10241, _lo_10240, _start_10227, D, G, ) = kernel_ca334cb7d5f24dbd8220dce887aff1c2(__active_10261_stored_10315, __active_10261_stored_10316, __active_10261_size_10317, __active_10261_size_10318, ___D_reached_10242_new_10268_alt_10321, ___D_reached_10242_new_10268_in_dense_10324, __D_bucket_10228_prev_10260, __D_reached_10242_new_10268, __active_10261_alt_10304, _G_stored_10332, _G_stored_10345, _active_10261, _bucket_10238, _delta_10226, _hi_10241, _lo_10240, _start_10227, D, G, __active_10261_use_dense_10309, __active_10261_to_sparse_10319)
                            __active_10261_size_10317 = glam_release!(__active_10261_size_10317, glam_args)
                            __active_10261_size_10318 = glam_release!(__active_10261_size_10318, glam_args)
                            __active_10261_stored_10315 = glam_release!(__active_10261_stored_10315, glam_args)
                            __active_10261_stored_10316 = glam_release!(__active_10261_stored_10316, glam_args)
                            if __active_10261_to_sparse_10319[]
                                __active_10261_to_sparse_10319 = glam_release!(__active_10261_to_sparse_10319, glam_args)
                                __active_10261_alt_10304 = glam_release!(__active_10261_alt_10304, glam_args)
                                __active_10261_alt_10304 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_10261, 0), finch_size(_active_10261, 1), ))
                                (___D_reached_10242_new_10268_alt_10321, ___D_reached_10242_new_10268_in_dense_10324, __D_bucket_10228_prev_10260, __D_reached_10242_new_10268, __active_10261_alt_10304, __active_10261_use_dense_10309, _G_stored_10332, _G_stored_10345, _active_10261, _bucket_10238, _delta_10226, _hi_10241, _lo_10240, _start_10227, D, G, ) = kernel_594302dcc8ba4c5b90970695c9fc9b88(_active_10261, ___D_reached_10242_new_10268_alt_10321, ___D_reached_10242_new_10268_in_dense_10324, __D_bucket_10228_prev_10260, __D_reached_10242_new_10268, __active_10261_use_dense_10309, _G_stored_10332, _G_stored_10345, _bucket_10238, _delta_10226, _hi_10241, _lo_10240, _start_10227, D, G, __active_10261_alt_10304, finch_size(_active_10261, 0), finch_size(_active_10261, 1))
                            else
                                __active_10261_to_sparse_10319 = glam_release!(__active_10261_to_sparse_10319, glam_args)
                            end
                        else
                            __active_10261_alt_10304 = glam_release!(__active_10261_alt_10304, glam_args)
                            __active_10261_alt_10304 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_reached_10242_new_10268, 0), finch_size(__D_reached_10242_new_10268, 1), ))
                            __lo_10240_local_11682 = Finch.Scalar{0.0, Float64}(0.0)
                            __hi_10241_local_11685 = Finch.Scalar{0.0, Float64}(0.0)
                            (___D_reached_10242_new_10268_alt_10321, ___D_reached_10242_new_10268_in_dense_10324, __D_bucket_10228_prev_10260, __D_reached_10242_new_10268, __active_10261_alt_10304, __active_10261_use_dense_10309, _G_stored_10332, _G_stored_10345, _active_10261, _bucket_10238, _delta_10226, _hi_10241, _lo_10240, _start_10227, D, G, ) = kernel_a5dcf83a697c4a51833fe5f29ec16cf1(__D_reached_10242_new_10268, __D_bucket_10228_prev_10260, D, _lo_10240, _hi_10241, ___D_reached_10242_new_10268_alt_10321, ___D_reached_10242_new_10268_in_dense_10324, __active_10261_use_dense_10309, _G_stored_10332, _G_stored_10345, _active_10261, _bucket_10238, _delta_10226, _start_10227, G, __active_10261_alt_10304, __lo_10240_local_11682, __hi_10241_local_11685, finch_size(__D_reached_10242_new_10268, 0), finch_size(__D_reached_10242_new_10268, 1))
                            __hi_10241_local_11685 = glam_release!(__hi_10241_local_11685, glam_args)
                            __lo_10240_local_11682 = glam_release!(__lo_10240_local_11682, glam_args)
                        end
                    else
                        (___D_reached_10242_new_10268_alt_10321, ___D_reached_10242_new_10268_in_dense_10324, __D_bucket_10228_prev_10260, __D_reached_10242_new_10268, __active_10261_alt_10304, _G_stored_10332, _G_stored_10345, _active_10261, _bucket_10238, _delta_10226, _hi_10241, _lo_10240, _start_10227, D, G, ) = kernel_7709e1aa07144685a7732f9a66800da0(D, ___D_reached_10242_new_10268_alt_10321, ___D_reached_10242_new_10268_in_dense_10324, __D_bucket_10228_prev_10260, __D_reached_10242_new_10268, __active_10261_alt_10304, _G_stored_10332, _G_stored_10345, _active_10261, _bucket_10238, _delta_10226, _hi_10241, _lo_10240, _start_10227, G, finch_size(D, 0), finch_size(D, 1))
                        __active_10261_size_10310 = glam_size(_active_10261, 0)
                        __active_10261_size_10311 = glam_size(_active_10261, 1)
                        ___D_reached_10242_new_10268_stored_10312 = glam_dimension_size(___D_reached_10242_new_10268_alt_10321, 0)
                        ___D_reached_10242_new_10268_stored_10313 = glam_dimension_size(___D_reached_10242_new_10268_alt_10321, 1)
                        __active_10261_est_10314 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        __active_10261_use_dense_10309 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___D_reached_10242_new_10268_alt_10321, ___D_reached_10242_new_10268_in_dense_10324, __D_bucket_10228_prev_10260, __D_reached_10242_new_10268, __active_10261_alt_10304, __active_10261_use_dense_10309, _G_stored_10332, _G_stored_10345, _active_10261, _bucket_10238, _delta_10226, _hi_10241, _lo_10240, _start_10227, D, G, ) = kernel_fac451358a0345be8c46da0ab92ad952(___D_reached_10242_new_10268_stored_10312, ___D_reached_10242_new_10268_stored_10313, __active_10261_size_10310, __active_10261_size_10311, ___D_reached_10242_new_10268_alt_10321, ___D_reached_10242_new_10268_in_dense_10324, __D_bucket_10228_prev_10260, __D_reached_10242_new_10268, __active_10261_alt_10304, _G_stored_10332, _G_stored_10345, _active_10261, _bucket_10238, _delta_10226, _hi_10241, _lo_10240, _start_10227, D, G, __active_10261_est_10314, __active_10261_use_dense_10309)
                        ___D_reached_10242_new_10268_stored_10312 = glam_release!(___D_reached_10242_new_10268_stored_10312, glam_args)
                        ___D_reached_10242_new_10268_stored_10313 = glam_release!(___D_reached_10242_new_10268_stored_10313, glam_args)
                        __active_10261_est_10314 = glam_release!(__active_10261_est_10314, glam_args)
                        __active_10261_size_10310 = glam_release!(__active_10261_size_10310, glam_args)
                        __active_10261_size_10311 = glam_release!(__active_10261_size_10311, glam_args)
                        if __active_10261_use_dense_10309[]
                            __active_10261_nnz_count_10308 = glam_release!(__active_10261_nnz_count_10308, glam_args)
                            _active_10261 = glam_release!(_active_10261, glam_args)
                            _active_10261 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(___D_reached_10242_new_10268_alt_10321, 0), finch_size(___D_reached_10242_new_10268_alt_10321, 1), ))
                            __active_10261_nnz_count_10308 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            __lo_10240_local_11896 = Finch.Scalar{0.0, Float64}(0.0)
                            __hi_10241_local_11899 = Finch.Scalar{0.0, Float64}(0.0)
                            ___active_10261_nnz_count_10308_local_11902 = Finch.Scalar{0, Int64}(0)
                            (___D_reached_10242_new_10268_alt_10321, ___D_reached_10242_new_10268_in_dense_10324, __D_bucket_10228_prev_10260, __D_reached_10242_new_10268, __active_10261_alt_10304, _G_stored_10332, _G_stored_10345, _active_10261, _bucket_10238, _delta_10226, _hi_10241, _lo_10240, _start_10227, D, G, __active_10261_nnz_count_10308, ) = kernel_86f437c1005a4a1db1b885e84284cfa5(___D_reached_10242_new_10268_alt_10321, __D_bucket_10228_prev_10260, D, _lo_10240, _hi_10241, ___D_reached_10242_new_10268_in_dense_10324, __D_reached_10242_new_10268, __active_10261_alt_10304, _G_stored_10332, _G_stored_10345, _bucket_10238, _delta_10226, _start_10227, G, _active_10261, __active_10261_nnz_count_10308, __lo_10240_local_11896, __hi_10241_local_11899, ___active_10261_nnz_count_10308_local_11902, finch_size(___D_reached_10242_new_10268_alt_10321, 0), finch_size(___D_reached_10242_new_10268_alt_10321, 1))
                            ___active_10261_nnz_count_10308_local_11902 = glam_release!(___active_10261_nnz_count_10308_local_11902, glam_args)
                            __active_10261_use_dense_10309 = glam_release!(__active_10261_use_dense_10309, glam_args)
                            __hi_10241_local_11899 = glam_release!(__hi_10241_local_11899, glam_args)
                            __lo_10240_local_11896 = glam_release!(__lo_10240_local_11896, glam_args)
                            __active_10261_stored_10315 = glam_nnz(_active_10261, __active_10261_nnz_count_10308, 0)
                            __active_10261_stored_10316 = glam_nnz(_active_10261, __active_10261_nnz_count_10308, 1)
                            __active_10261_size_10317 = glam_size(_active_10261, 0)
                            __active_10261_size_10318 = glam_size(_active_10261, 1)
                            __active_10261_use_dense_10309 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            __active_10261_to_sparse_10319 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (___D_reached_10242_new_10268_alt_10321, ___D_reached_10242_new_10268_in_dense_10324, __D_bucket_10228_prev_10260, __D_reached_10242_new_10268, __active_10261_alt_10304, __active_10261_to_sparse_10319, __active_10261_use_dense_10309, _G_stored_10332, _G_stored_10345, _active_10261, _bucket_10238, _delta_10226, _hi_10241, _lo_10240, _start_10227, D, G, ) = kernel_ca334cb7d5f24dbd8220dce887aff1c2(__active_10261_stored_10315, __active_10261_stored_10316, __active_10261_size_10317, __active_10261_size_10318, ___D_reached_10242_new_10268_alt_10321, ___D_reached_10242_new_10268_in_dense_10324, __D_bucket_10228_prev_10260, __D_reached_10242_new_10268, __active_10261_alt_10304, _G_stored_10332, _G_stored_10345, _active_10261, _bucket_10238, _delta_10226, _hi_10241, _lo_10240, _start_10227, D, G, __active_10261_use_dense_10309, __active_10261_to_sparse_10319)
                            __active_10261_size_10317 = glam_release!(__active_10261_size_10317, glam_args)
                            __active_10261_size_10318 = glam_release!(__active_10261_size_10318, glam_args)
                            __active_10261_stored_10315 = glam_release!(__active_10261_stored_10315, glam_args)
                            __active_10261_stored_10316 = glam_release!(__active_10261_stored_10316, glam_args)
                            if __active_10261_to_sparse_10319[]
                                __active_10261_to_sparse_10319 = glam_release!(__active_10261_to_sparse_10319, glam_args)
                                __active_10261_alt_10304 = glam_release!(__active_10261_alt_10304, glam_args)
                                __active_10261_alt_10304 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_10261, 0), finch_size(_active_10261, 1), ))
                                (___D_reached_10242_new_10268_alt_10321, ___D_reached_10242_new_10268_in_dense_10324, __D_bucket_10228_prev_10260, __D_reached_10242_new_10268, __active_10261_alt_10304, __active_10261_use_dense_10309, _G_stored_10332, _G_stored_10345, _active_10261, _bucket_10238, _delta_10226, _hi_10241, _lo_10240, _start_10227, D, G, ) = kernel_594302dcc8ba4c5b90970695c9fc9b88(_active_10261, ___D_reached_10242_new_10268_alt_10321, ___D_reached_10242_new_10268_in_dense_10324, __D_bucket_10228_prev_10260, __D_reached_10242_new_10268, __active_10261_use_dense_10309, _G_stored_10332, _G_stored_10345, _bucket_10238, _delta_10226, _hi_10241, _lo_10240, _start_10227, D, G, __active_10261_alt_10304, finch_size(_active_10261, 0), finch_size(_active_10261, 1))
                            else
                                __active_10261_to_sparse_10319 = glam_release!(__active_10261_to_sparse_10319, glam_args)
                            end
                        else
                            __active_10261_alt_10304 = glam_release!(__active_10261_alt_10304, glam_args)
                            __active_10261_alt_10304 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(___D_reached_10242_new_10268_alt_10321, 0), finch_size(___D_reached_10242_new_10268_alt_10321, 1), ))
                            __lo_10240_local_11953 = Finch.Scalar{0.0, Float64}(0.0)
                            __hi_10241_local_11956 = Finch.Scalar{0.0, Float64}(0.0)
                            (___D_reached_10242_new_10268_alt_10321, ___D_reached_10242_new_10268_in_dense_10324, __D_bucket_10228_prev_10260, __D_reached_10242_new_10268, __active_10261_alt_10304, __active_10261_use_dense_10309, _G_stored_10332, _G_stored_10345, _active_10261, _bucket_10238, _delta_10226, _hi_10241, _lo_10240, _start_10227, D, G, ) = kernel_2c87cd127026404f9ceb9e9e06510b07(___D_reached_10242_new_10268_alt_10321, __D_bucket_10228_prev_10260, D, _lo_10240, _hi_10241, ___D_reached_10242_new_10268_in_dense_10324, __D_reached_10242_new_10268, __active_10261_use_dense_10309, _G_stored_10332, _G_stored_10345, _active_10261, _bucket_10238, _delta_10226, _start_10227, G, __active_10261_alt_10304, __lo_10240_local_11953, __hi_10241_local_11956, finch_size(___D_reached_10242_new_10268_alt_10321, 0), finch_size(___D_reached_10242_new_10268_alt_10321, 1))
                            __hi_10241_local_11956 = glam_release!(__hi_10241_local_11956, glam_args)
                            __lo_10240_local_11953 = glam_release!(__lo_10240_local_11953, glam_args)
                        end
                    end
                    __active_10261_in_dense_10307 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (___D_reached_10242_new_10268_alt_10321, ___D_reached_10242_new_10268_in_dense_10324, __D_bucket_10228_prev_10260, __D_reached_10242_new_10268, __active_10261_alt_10304, __active_10261_in_dense_10307, __active_10261_use_dense_10309, _G_stored_10332, _G_stored_10345, _active_10261, _bucket_10238, _delta_10226, _hi_10241, _lo_10240, _start_10227, D, G, ) = kernel_d7e6fbc044014ec7a7d8ef28356b93a6(__active_10261_use_dense_10309, ___D_reached_10242_new_10268_alt_10321, ___D_reached_10242_new_10268_in_dense_10324, __D_bucket_10228_prev_10260, __D_reached_10242_new_10268, __active_10261_alt_10304, _G_stored_10332, _G_stored_10345, _active_10261, _bucket_10238, _delta_10226, _hi_10241, _lo_10240, _start_10227, D, G, __active_10261_in_dense_10307)
                    if __active_10261_use_dense_10309[]
                        __active_10261_use_dense_10309 = glam_release!(__active_10261_use_dense_10309, glam_args)
                        _changed_10269 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __lo_10240_local_12115 = Finch.Scalar{0.0, Float64}(0.0)
                        __hi_10241_local_12118 = Finch.Scalar{0.0, Float64}(0.0)
                        __changed_10269_local_12121 = Finch.Scalar{false, Bool}(false)
                        (___D_reached_10242_new_10268_alt_10321, ___D_reached_10242_new_10268_in_dense_10324, __D_bucket_10228_prev_10260, __D_reached_10242_new_10268, __active_10261_alt_10304, __active_10261_in_dense_10307, _G_stored_10332, _G_stored_10345, _active_10261, _bucket_10238, _changed_10269, _delta_10226, _hi_10241, _lo_10240, _start_10227, D, G, ) = kernel_43823139d715437189a09fdbf30b46cf(_active_10261, D, _lo_10240, _hi_10241, __D_bucket_10228_prev_10260, ___D_reached_10242_new_10268_alt_10321, ___D_reached_10242_new_10268_in_dense_10324, __D_reached_10242_new_10268, __active_10261_alt_10304, __active_10261_in_dense_10307, _G_stored_10332, _G_stored_10345, _bucket_10238, _delta_10226, _start_10227, G, _changed_10269, __lo_10240_local_12115, __hi_10241_local_12118, __changed_10269_local_12121, finch_size(_active_10261, 0), finch_size(_active_10261, 1))
                        __changed_10269_local_12121 = glam_release!(__changed_10269_local_12121, glam_args)
                        __hi_10241_local_12118 = glam_release!(__hi_10241_local_12118, glam_args)
                        __lo_10240_local_12115 = glam_release!(__lo_10240_local_12115, glam_args)
                    else
                        __active_10261_use_dense_10309 = glam_release!(__active_10261_use_dense_10309, glam_args)
                        _changed_10269 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __lo_10240_local_12176 = Finch.Scalar{0.0, Float64}(0.0)
                        __hi_10241_local_12179 = Finch.Scalar{0.0, Float64}(0.0)
                        __changed_10269_local_12182 = Finch.Scalar{false, Bool}(false)
                        (___D_reached_10242_new_10268_alt_10321, ___D_reached_10242_new_10268_in_dense_10324, __D_bucket_10228_prev_10260, __D_reached_10242_new_10268, __active_10261_alt_10304, __active_10261_in_dense_10307, _G_stored_10332, _G_stored_10345, _active_10261, _bucket_10238, _changed_10269, _delta_10226, _hi_10241, _lo_10240, _start_10227, D, G, ) = kernel_5ca8c8b41a0442ed99c1b9dcb729dd75(__active_10261_alt_10304, D, _lo_10240, _hi_10241, __D_bucket_10228_prev_10260, ___D_reached_10242_new_10268_alt_10321, ___D_reached_10242_new_10268_in_dense_10324, __D_reached_10242_new_10268, __active_10261_in_dense_10307, _G_stored_10332, _G_stored_10345, _active_10261, _bucket_10238, _delta_10226, _start_10227, G, _changed_10269, __lo_10240_local_12176, __hi_10241_local_12179, __changed_10269_local_12182, finch_size(__active_10261_alt_10304, 0), finch_size(__active_10261_alt_10304, 1))
                        __changed_10269_local_12182 = glam_release!(__changed_10269_local_12182, glam_args)
                        __hi_10241_local_12179 = glam_release!(__hi_10241_local_12179, glam_args)
                        __lo_10240_local_12176 = glam_release!(__lo_10240_local_12176, glam_args)
                    end
                end
                _changed_10269 = glam_release!(_changed_10269, glam_args)
                __active_10261_in_alt_10320 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (___D_reached_10242_new_10268_alt_10321, ___D_reached_10242_new_10268_in_dense_10324, __D_reached_10242_new_10268, __active_10261_alt_10304, __active_10261_in_alt_10320, _G_stored_10332, _G_stored_10345, _bucket_10238, _delta_10226, _start_10227, D, G, ) = kernel_053d7f1403654497bcbd1417a9f1065f(__active_10261_in_dense_10307, ___D_reached_10242_new_10268_alt_10321, ___D_reached_10242_new_10268_in_dense_10324, __D_reached_10242_new_10268, __active_10261_alt_10304, _G_stored_10332, _G_stored_10345, _bucket_10238, _delta_10226, _start_10227, D, G, __active_10261_in_alt_10320)
                __D_bucket_10228_prev_10260 = glam_release!(__D_bucket_10228_prev_10260, glam_args)
                __active_10261_in_dense_10307 = glam_release!(__active_10261_in_dense_10307, glam_args)
                __active_10261_nnz_count_10308 = glam_release!(__active_10261_nnz_count_10308, glam_args)
                _active_10261 = glam_release!(_active_10261, glam_args)
                _hi_10241 = glam_release!(_hi_10241, glam_args)
                _lo_10240 = glam_release!(_lo_10240, glam_args)
                if __active_10261_in_alt_10320[]
                    __active_10261_in_alt_10320 = glam_release!(__active_10261_in_alt_10320, glam_args)
                else
                    __active_10261_in_alt_10320 = glam_release!(__active_10261_in_alt_10320, glam_args)
                end
                ___D_reached_10242_new_10268_in_alt_10352 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (___D_reached_10242_new_10268_alt_10321, ___D_reached_10242_new_10268_in_alt_10352, __D_reached_10242_new_10268, __active_10261_alt_10304, _G_stored_10332, _G_stored_10345, _bucket_10238, _delta_10226, _start_10227, D, G, ) = kernel_fb5d02b76b35424b8193c981d6cf2398(___D_reached_10242_new_10268_in_dense_10324, ___D_reached_10242_new_10268_alt_10321, __D_reached_10242_new_10268, __active_10261_alt_10304, _G_stored_10332, _G_stored_10345, _bucket_10238, _delta_10226, _start_10227, D, G, ___D_reached_10242_new_10268_in_alt_10352)
                ___D_reached_10242_new_10268_in_dense_10324 = glam_release!(___D_reached_10242_new_10268_in_dense_10324, glam_args)
                if ___D_reached_10242_new_10268_in_alt_10352[]
                    ___D_reached_10242_new_10268_in_alt_10352 = glam_release!(___D_reached_10242_new_10268_in_alt_10352, glam_args)
                    ___D_reached_10242_new_10268_nnz_count_10325 = glam_release!(___D_reached_10242_new_10268_nnz_count_10325, glam_args)
                    __D_reached_10242_new_10268 = glam_release!(__D_reached_10242_new_10268, glam_args)
                    __D_reached_10242_new_10268 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(___D_reached_10242_new_10268_alt_10321, 0), finch_size(___D_reached_10242_new_10268_alt_10321, 1), ))
                    ___D_reached_10242_new_10268_nnz_count_10325 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    ____D_reached_10242_new_10268_nnz_count_10325_local_12253 = Finch.Scalar{0, Int64}(0)
                    (___D_reached_10242_new_10268_alt_10321, __D_reached_10242_new_10268, __active_10261_alt_10304, _G_stored_10332, _G_stored_10345, _bucket_10238, _delta_10226, _start_10227, D, G, ___D_reached_10242_new_10268_nnz_count_10325, ) = kernel_8a80510c70774470adc175db913d927d(___D_reached_10242_new_10268_alt_10321, __active_10261_alt_10304, _G_stored_10332, _G_stored_10345, _bucket_10238, _delta_10226, _start_10227, D, G, __D_reached_10242_new_10268, ___D_reached_10242_new_10268_nnz_count_10325, ____D_reached_10242_new_10268_nnz_count_10325_local_12253, finch_size(___D_reached_10242_new_10268_alt_10321, 0), finch_size(___D_reached_10242_new_10268_alt_10321, 1))
                    ____D_reached_10242_new_10268_nnz_count_10325_local_12253 = glam_release!(____D_reached_10242_new_10268_nnz_count_10325_local_12253, glam_args)
                else
                    ___D_reached_10242_new_10268_in_alt_10352 = glam_release!(___D_reached_10242_new_10268_in_alt_10352, glam_args)
                end
                _remaining_10239 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _condition_10245 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __bucket_10238_local_12292 = Finch.Scalar{0, Int64}(0)
                __start_10227_local_12295 = Finch.Scalar{Inf, Float64}(Inf)
                __delta_10226_local_12298 = Finch.Scalar{0.0, Float64}(0.0)
                __remaining_10239_local_12301 = Finch.Scalar{0, Int64}(0)
                (___D_reached_10242_new_10268_alt_10321, __D_reached_10242_new_10268, __active_10261_alt_10304, _G_stored_10332, _G_stored_10345, _bucket_10238, _condition_10245, _delta_10226, _start_10227, D, G, ) = kernel_c96855df7cfb43fe92332fef65a635f2(_bucket_10238, D, _start_10227, _delta_10226, ___D_reached_10242_new_10268_alt_10321, __D_reached_10242_new_10268, __active_10261_alt_10304, _G_stored_10332, _G_stored_10345, G, _remaining_10239, _condition_10245, __bucket_10238_local_12292, __start_10227_local_12295, __delta_10226_local_12298, __remaining_10239_local_12301, finch_size(D, 0), finch_size(D, 1))
                __bucket_10238_local_12292 = glam_release!(__bucket_10238_local_12292, glam_args)
                __delta_10226_local_12298 = glam_release!(__delta_10226_local_12298, glam_args)
                __remaining_10239_local_12301 = glam_release!(__remaining_10239_local_12301, glam_args)
                __start_10227_local_12295 = glam_release!(__start_10227_local_12295, glam_args)
                _remaining_10239 = glam_release!(_remaining_10239, glam_args)
            end
            _condition_10245 = glam_release!(_condition_10245, glam_args)
            ___D_reached_10242_new_10268_alt_10321 = glam_release!(___D_reached_10242_new_10268_alt_10321, glam_args)
            ___D_reached_10242_new_10268_nnz_count_10325 = glam_release!(___D_reached_10242_new_10268_nnz_count_10325, glam_args)
            __D_reached_10242_new_10268 = glam_release!(__D_reached_10242_new_10268, glam_args)
            __active_10261_alt_10304 = glam_release!(__active_10261_alt_10304, glam_args)
            _G_stored_10332 = glam_release!(_G_stored_10332, glam_args)
            _G_stored_10345 = glam_release!(_G_stored_10345, glam_args)
            _bucket_10238 = glam_release!(_bucket_10238, glam_args)
            _delta_10226 = glam_release!(_delta_10226, glam_args)
            _start_10227 = glam_release!(_start_10227, glam_args)
        else
            _condition_10257 = glam_release!(_condition_10257, glam_args)
            _G_L_10231 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            _G_H_10234 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            __delta_10226_local_10651 = Finch.Scalar{0.0, Float64}(0.0)
            (_G_H_10234, _G_L_10231, _delta_10226, _init_arg_10229, _init_arg_10230, _start_10227, D, ) = kernel_30fb21a9ece34bea8764cb86e1f61825(_delta_10226, G, _init_arg_10229, _init_arg_10230, _start_10227, D, _G_L_10231, _G_H_10234, __delta_10226_local_10651, finch_size(G, 0), finch_size(G, 1))
            __delta_10226_local_10651 = glam_release!(__delta_10226_local_10651, glam_args)
            _D_bucket_10228 = glam_release!(_D_bucket_10228, glam_args)
            _D_reached_10250 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_10229[]) * Int(_init_arg_10230[]))), Int(_init_arg_10230[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_10229[]) + 1)), zeros(Bool, Int(_init_arg_10229[]) * Int(_init_arg_10230[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_10229[])))
            _init_arg_10229 = glam_release!(_init_arg_10229, glam_args)
            _init_arg_10230 = glam_release!(_init_arg_10230, glam_args)
            _bucket_10246 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _remaining_10247 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _condition_10256 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_D_reached_10250, _G_H_10234, _G_L_10231, _bucket_10246, _condition_10256, _delta_10226, _start_10227, D, ) = kernel_47a1f0853688462fa48625e1e15d22a2(_D_reached_10250, _G_H_10234, _G_L_10231, _delta_10226, _start_10227, D, _bucket_10246, _remaining_10247, _condition_10256)
            _remaining_10247 = glam_release!(_remaining_10247, glam_args)
            while _condition_10256[]
                _condition_10256 = glam_release!(_condition_10256, glam_args)
                _lo_10248 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_10249 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _active_10263 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                __D_bucket_10228_prev_10262 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                __active_10263_nnz_count_10357 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                __lo_10248_local_12370 = Finch.Scalar{0.0, Float64}(0.0)
                __hi_10249_local_12373 = Finch.Scalar{0.0, Float64}(0.0)
                ___active_10263_nnz_count_10357_local_12376 = Finch.Scalar{0, Int64}(0)
                (__D_bucket_10228_prev_10262, _D_reached_10250, _G_H_10234, _G_L_10231, _active_10263, _bucket_10246, _delta_10226, _hi_10249, _lo_10248, _start_10227, D, __active_10263_nnz_count_10357, ) = kernel_2c648ad293984379888c2855ba9fa5f2(_start_10227, _bucket_10246, _delta_10226, D, _D_reached_10250, _G_H_10234, _G_L_10231, _lo_10248, _hi_10249, _active_10263, __D_bucket_10228_prev_10262, __active_10263_nnz_count_10357, __lo_10248_local_12370, __hi_10249_local_12373, ___active_10263_nnz_count_10357_local_12376, finch_size(D, 0), finch_size(D, 1))
                ___active_10263_nnz_count_10357_local_12376 = glam_release!(___active_10263_nnz_count_10357_local_12376, glam_args)
                __hi_10249_local_12373 = glam_release!(__hi_10249_local_12373, glam_args)
                __lo_10248_local_12370 = glam_release!(__lo_10248_local_12370, glam_args)
                _init_arg_10290 = glam_size(_D_reached_10250, 0)
                _init_arg_10291 = glam_size(_D_reached_10250, 1)
                __D_reached_10250_new_10284 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_10290[]) * Int(_init_arg_10291[]))), Int(_init_arg_10291[])), Int(_init_arg_10290[])))
                _init_arg_10290 = glam_release!(_init_arg_10290, glam_args)
                _init_arg_10291 = glam_release!(_init_arg_10291, glam_args)
                ___D_reached_10250_new_10284_nnz_count_10374 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
                _changed_10285 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_bucket_10228_prev_10262, __D_reached_10250_new_10284, _D_reached_10250, _G_H_10234, _G_L_10231, _active_10263, _bucket_10246, _changed_10285, _delta_10226, _hi_10249, _lo_10248, _start_10227, D, ) = kernel_93ed3e15ebb5472083ddd1b4d04435ea(__D_bucket_10228_prev_10262, __D_reached_10250_new_10284, _D_reached_10250, _G_H_10234, _G_L_10231, _active_10263, _bucket_10246, _delta_10226, _hi_10249, _lo_10248, _start_10227, D, _changed_10285)
                _init_arg_10354 = glam_size(_active_10263, 0)
                _init_arg_10355 = glam_size(_active_10263, 1)
                __active_10263_alt_10353 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_10354[]) * Int(_init_arg_10355[]))), Int(_init_arg_10355[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_10354[]) + 1)), zeros(Bool, Int(_init_arg_10354[]) * Int(_init_arg_10355[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_10354[])))
                _init_arg_10354 = glam_release!(_init_arg_10354, glam_args)
                _init_arg_10355 = glam_release!(_init_arg_10355, glam_args)
                __active_10263_in_dense_10356 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_bucket_10228_prev_10262, __D_reached_10250_new_10284, __active_10263_alt_10353, __active_10263_in_dense_10356, _D_reached_10250, _G_H_10234, _G_L_10231, _active_10263, _bucket_10246, _changed_10285, _delta_10226, _hi_10249, _lo_10248, _start_10227, D, ) = kernel_b6df26204e024562970a0786c3ef0468(__D_bucket_10228_prev_10262, __D_reached_10250_new_10284, __active_10263_alt_10353, _D_reached_10250, _G_H_10234, _G_L_10231, _active_10263, _bucket_10246, _changed_10285, _delta_10226, _hi_10249, _lo_10248, _start_10227, D, __active_10263_in_dense_10356)
                _init_arg_10371 = glam_size(__D_reached_10250_new_10284, 0)
                _init_arg_10372 = glam_size(__D_reached_10250_new_10284, 1)
                ___D_reached_10250_new_10284_alt_10370 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_10371[]) * Int(_init_arg_10372[]))), Int(_init_arg_10372[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_10371[]) + 1)), zeros(Bool, Int(_init_arg_10371[]) * Int(_init_arg_10372[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_10371[])))
                _init_arg_10371 = glam_release!(_init_arg_10371, glam_args)
                _init_arg_10372 = glam_release!(_init_arg_10372, glam_args)
                ___D_reached_10250_new_10284_in_dense_10373 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (___D_reached_10250_new_10284_alt_10370, ___D_reached_10250_new_10284_in_dense_10373, __D_bucket_10228_prev_10262, __D_reached_10250_new_10284, __active_10263_alt_10353, __active_10263_in_dense_10356, _D_reached_10250, _G_H_10234, _G_L_10231, _active_10263, _bucket_10246, _changed_10285, _delta_10226, _hi_10249, _lo_10248, _start_10227, D, ) = kernel_47d32589a78e4a89b20be1274d863440(___D_reached_10250_new_10284_alt_10370, __D_bucket_10228_prev_10262, __D_reached_10250_new_10284, __active_10263_alt_10353, __active_10263_in_dense_10356, _D_reached_10250, _G_H_10234, _G_L_10231, _active_10263, _bucket_10246, _changed_10285, _delta_10226, _hi_10249, _lo_10248, _start_10227, D, ___D_reached_10250_new_10284_in_dense_10373)
                __G_L_10231_stored_10381 = glam_dimension_size(_G_L_10231, 1)
                __G_L_10231_stored_10394 = glam_dimension_size(_G_L_10231, 1)
                while _changed_10285[]
                    _changed_10285 = glam_release!(_changed_10285, glam_args)
                    ___D_reached_10250_new_10284_in_dense_10373 = glam_release!(___D_reached_10250_new_10284_in_dense_10373, glam_args)
                    if __active_10263_in_dense_10356[]
                        __active_10263_in_dense_10356 = glam_release!(__active_10263_in_dense_10356, glam_args)
                        ___D_reached_10250_new_10284_size_10376 = glam_size(__D_reached_10250_new_10284, 0)
                        ___D_reached_10250_new_10284_size_10377 = glam_size(__D_reached_10250_new_10284, 1)
                        __active_10263_stored_10378 = glam_nnz(_active_10263, __active_10263_nnz_count_10357, 0)
                        __active_10263_stored_10379 = glam_nnz(_active_10263, __active_10263_nnz_count_10357, 1)
                        __G_L_10231_size_10380 = glam_size(_G_L_10231, 0)
                        ___D_reached_10250_new_10284_est_10382 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        ___D_reached_10250_new_10284_use_dense_10375 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___D_reached_10250_new_10284_alt_10370, ___D_reached_10250_new_10284_use_dense_10375, __D_bucket_10228_prev_10262, __D_reached_10250_new_10284, __G_L_10231_stored_10381, __G_L_10231_stored_10394, __active_10263_alt_10353, _D_reached_10250, _G_H_10234, _G_L_10231, _active_10263, _bucket_10246, _delta_10226, _hi_10249, _lo_10248, _start_10227, D, ) = kernel_4bbb0cf06ff74a76a6a52419083a02b1(__active_10263_stored_10378, __active_10263_stored_10379, __G_L_10231_size_10380, __G_L_10231_stored_10381, ___D_reached_10250_new_10284_size_10376, ___D_reached_10250_new_10284_size_10377, ___D_reached_10250_new_10284_alt_10370, __D_bucket_10228_prev_10262, __D_reached_10250_new_10284, __G_L_10231_stored_10394, __active_10263_alt_10353, _D_reached_10250, _G_H_10234, _G_L_10231, _active_10263, _bucket_10246, _delta_10226, _hi_10249, _lo_10248, _start_10227, D, ___D_reached_10250_new_10284_est_10382, ___D_reached_10250_new_10284_use_dense_10375)
                        ___D_reached_10250_new_10284_est_10382 = glam_release!(___D_reached_10250_new_10284_est_10382, glam_args)
                        ___D_reached_10250_new_10284_size_10376 = glam_release!(___D_reached_10250_new_10284_size_10376, glam_args)
                        ___D_reached_10250_new_10284_size_10377 = glam_release!(___D_reached_10250_new_10284_size_10377, glam_args)
                        __G_L_10231_size_10380 = glam_release!(__G_L_10231_size_10380, glam_args)
                        __active_10263_stored_10378 = glam_release!(__active_10263_stored_10378, glam_args)
                        __active_10263_stored_10379 = glam_release!(__active_10263_stored_10379, glam_args)
                        if ___D_reached_10250_new_10284_use_dense_10375[]
                            ___D_reached_10250_new_10284_nnz_count_10374 = glam_release!(___D_reached_10250_new_10284_nnz_count_10374, glam_args)
                            __D_reached_10250_new_10284 = glam_release!(__D_reached_10250_new_10284, glam_args)
                            __D_reached_10250_new_10284 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_active_10263, 0), finch_size(_G_L_10231, 1), ))
                            ___D_reached_10250_new_10284_nnz_count_10374 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            ____D_reached_10250_new_10284_nnz_count_10374_local_12670 = Finch.Scalar{0, Int64}(0)
                            (___D_reached_10250_new_10284_alt_10370, __D_bucket_10228_prev_10262, __D_reached_10250_new_10284, __G_L_10231_stored_10381, __G_L_10231_stored_10394, __active_10263_alt_10353, _D_reached_10250, _G_H_10234, _G_L_10231, _active_10263, _bucket_10246, _delta_10226, _hi_10249, _lo_10248, _start_10227, D, ___D_reached_10250_new_10284_nnz_count_10374, ) = kernel_46c9cf7e8e7c473bb28a4900eaab19d9(_active_10263, _G_L_10231, ___D_reached_10250_new_10284_alt_10370, __D_bucket_10228_prev_10262, __G_L_10231_stored_10381, __G_L_10231_stored_10394, __active_10263_alt_10353, _D_reached_10250, _G_H_10234, _bucket_10246, _delta_10226, _hi_10249, _lo_10248, _start_10227, D, __D_reached_10250_new_10284, ___D_reached_10250_new_10284_nnz_count_10374, ____D_reached_10250_new_10284_nnz_count_10374_local_12670, finch_size(_active_10263, 0), finch_size(_active_10263, 1), finch_size(_G_L_10231, 1))
                            ____D_reached_10250_new_10284_nnz_count_10374_local_12670 = glam_release!(____D_reached_10250_new_10284_nnz_count_10374_local_12670, glam_args)
                            ___D_reached_10250_new_10284_use_dense_10375 = glam_release!(___D_reached_10250_new_10284_use_dense_10375, glam_args)
                            ___D_reached_10250_new_10284_stored_10383 = glam_nnz(__D_reached_10250_new_10284, ___D_reached_10250_new_10284_nnz_count_10374, 0)
                            ___D_reached_10250_new_10284_stored_10384 = glam_nnz(__D_reached_10250_new_10284, ___D_reached_10250_new_10284_nnz_count_10374, 1)
                            ___D_reached_10250_new_10284_size_10385 = glam_size(__D_reached_10250_new_10284, 0)
                            ___D_reached_10250_new_10284_size_10386 = glam_size(__D_reached_10250_new_10284, 1)
                            ___D_reached_10250_new_10284_use_dense_10375 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            ___D_reached_10250_new_10284_to_sparse_10387 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (___D_reached_10250_new_10284_alt_10370, ___D_reached_10250_new_10284_to_sparse_10387, ___D_reached_10250_new_10284_use_dense_10375, __D_bucket_10228_prev_10262, __D_reached_10250_new_10284, __G_L_10231_stored_10381, __G_L_10231_stored_10394, __active_10263_alt_10353, _D_reached_10250, _G_H_10234, _G_L_10231, _active_10263, _bucket_10246, _delta_10226, _hi_10249, _lo_10248, _start_10227, D, ) = kernel_3424ce5f3052403fb0c60dad23551cc8(___D_reached_10250_new_10284_stored_10383, ___D_reached_10250_new_10284_stored_10384, ___D_reached_10250_new_10284_size_10385, ___D_reached_10250_new_10284_size_10386, ___D_reached_10250_new_10284_alt_10370, __D_bucket_10228_prev_10262, __D_reached_10250_new_10284, __G_L_10231_stored_10381, __G_L_10231_stored_10394, __active_10263_alt_10353, _D_reached_10250, _G_H_10234, _G_L_10231, _active_10263, _bucket_10246, _delta_10226, _hi_10249, _lo_10248, _start_10227, D, ___D_reached_10250_new_10284_use_dense_10375, ___D_reached_10250_new_10284_to_sparse_10387)
                            ___D_reached_10250_new_10284_size_10385 = glam_release!(___D_reached_10250_new_10284_size_10385, glam_args)
                            ___D_reached_10250_new_10284_size_10386 = glam_release!(___D_reached_10250_new_10284_size_10386, glam_args)
                            ___D_reached_10250_new_10284_stored_10383 = glam_release!(___D_reached_10250_new_10284_stored_10383, glam_args)
                            ___D_reached_10250_new_10284_stored_10384 = glam_release!(___D_reached_10250_new_10284_stored_10384, glam_args)
                            if ___D_reached_10250_new_10284_to_sparse_10387[]
                                ___D_reached_10250_new_10284_to_sparse_10387 = glam_release!(___D_reached_10250_new_10284_to_sparse_10387, glam_args)
                                ___D_reached_10250_new_10284_alt_10370 = glam_release!(___D_reached_10250_new_10284_alt_10370, glam_args)
                                ___D_reached_10250_new_10284_alt_10370 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_reached_10250_new_10284, 0), finch_size(__D_reached_10250_new_10284, 1), ))
                                (___D_reached_10250_new_10284_alt_10370, ___D_reached_10250_new_10284_use_dense_10375, __D_bucket_10228_prev_10262, __D_reached_10250_new_10284, __G_L_10231_stored_10381, __G_L_10231_stored_10394, __active_10263_alt_10353, _D_reached_10250, _G_H_10234, _G_L_10231, _active_10263, _bucket_10246, _delta_10226, _hi_10249, _lo_10248, _start_10227, D, ) = kernel_c5444ffd8042444e83b4148e4ae185a9(__D_reached_10250_new_10284, ___D_reached_10250_new_10284_use_dense_10375, __D_bucket_10228_prev_10262, __G_L_10231_stored_10381, __G_L_10231_stored_10394, __active_10263_alt_10353, _D_reached_10250, _G_H_10234, _G_L_10231, _active_10263, _bucket_10246, _delta_10226, _hi_10249, _lo_10248, _start_10227, D, ___D_reached_10250_new_10284_alt_10370, finch_size(__D_reached_10250_new_10284, 0), finch_size(__D_reached_10250_new_10284, 1))
                            else
                                ___D_reached_10250_new_10284_to_sparse_10387 = glam_release!(___D_reached_10250_new_10284_to_sparse_10387, glam_args)
                            end
                        else
                            ___D_reached_10250_new_10284_alt_10370 = glam_release!(___D_reached_10250_new_10284_alt_10370, glam_args)
                            ___D_reached_10250_new_10284_alt_10370 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_10263, 0), finch_size(_G_L_10231, 1), ))
                            (___D_reached_10250_new_10284_alt_10370, ___D_reached_10250_new_10284_use_dense_10375, __D_bucket_10228_prev_10262, __D_reached_10250_new_10284, __G_L_10231_stored_10381, __G_L_10231_stored_10394, __active_10263_alt_10353, _D_reached_10250, _G_H_10234, _G_L_10231, _active_10263, _bucket_10246, _delta_10226, _hi_10249, _lo_10248, _start_10227, D, ) = kernel_2e06ca0cb41c4fea9af02e011212b180(_active_10263, _G_L_10231, ___D_reached_10250_new_10284_use_dense_10375, __D_bucket_10228_prev_10262, __D_reached_10250_new_10284, __G_L_10231_stored_10381, __G_L_10231_stored_10394, __active_10263_alt_10353, _D_reached_10250, _G_H_10234, _bucket_10246, _delta_10226, _hi_10249, _lo_10248, _start_10227, D, ___D_reached_10250_new_10284_alt_10370, finch_size(_active_10263, 0), finch_size(_active_10263, 1), finch_size(_G_L_10231, 1))
                        end
                        ___D_reached_10250_new_10284_in_dense_10373 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___D_reached_10250_new_10284_alt_10370, ___D_reached_10250_new_10284_in_dense_10373, __D_bucket_10228_prev_10262, __D_reached_10250_new_10284, __G_L_10231_stored_10381, __G_L_10231_stored_10394, __active_10263_alt_10353, _D_reached_10250, _G_H_10234, _G_L_10231, _active_10263, _bucket_10246, _delta_10226, _hi_10249, _lo_10248, _start_10227, D, ) = kernel_17c16a7a12a2400ca0cacec02c5be251(___D_reached_10250_new_10284_use_dense_10375, ___D_reached_10250_new_10284_alt_10370, __D_bucket_10228_prev_10262, __D_reached_10250_new_10284, __G_L_10231_stored_10381, __G_L_10231_stored_10394, __active_10263_alt_10353, _D_reached_10250, _G_H_10234, _G_L_10231, _active_10263, _bucket_10246, _delta_10226, _hi_10249, _lo_10248, _start_10227, D, ___D_reached_10250_new_10284_in_dense_10373)
                        ___D_reached_10250_new_10284_use_dense_10375 = glam_release!(___D_reached_10250_new_10284_use_dense_10375, glam_args)
                    else
                        __active_10263_in_dense_10356 = glam_release!(__active_10263_in_dense_10356, glam_args)
                        ___D_reached_10250_new_10284_size_10389 = glam_size(__D_reached_10250_new_10284, 0)
                        ___D_reached_10250_new_10284_size_10390 = glam_size(__D_reached_10250_new_10284, 1)
                        ___active_10263_alt_10353_size_10391 = glam_size(__active_10263_alt_10353, 0)
                        ___active_10263_alt_10353_stored_10392 = glam_dimension_size(__active_10263_alt_10353, 1)
                        __G_L_10231_size_10393 = glam_size(_G_L_10231, 0)
                        ___D_reached_10250_new_10284_est_10395 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        ___D_reached_10250_new_10284_use_dense_10388 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___D_reached_10250_new_10284_alt_10370, ___D_reached_10250_new_10284_use_dense_10388, __D_bucket_10228_prev_10262, __D_reached_10250_new_10284, __G_L_10231_stored_10381, __G_L_10231_stored_10394, __active_10263_alt_10353, _D_reached_10250, _G_H_10234, _G_L_10231, _active_10263, _bucket_10246, _delta_10226, _hi_10249, _lo_10248, _start_10227, D, ) = kernel_590d16bec8a44fa38815923e637a45e4(___active_10263_alt_10353_size_10391, ___active_10263_alt_10353_stored_10392, __G_L_10231_size_10393, __G_L_10231_stored_10394, ___D_reached_10250_new_10284_size_10389, ___D_reached_10250_new_10284_size_10390, ___D_reached_10250_new_10284_alt_10370, __D_bucket_10228_prev_10262, __D_reached_10250_new_10284, __G_L_10231_stored_10381, __active_10263_alt_10353, _D_reached_10250, _G_H_10234, _G_L_10231, _active_10263, _bucket_10246, _delta_10226, _hi_10249, _lo_10248, _start_10227, D, ___D_reached_10250_new_10284_est_10395, ___D_reached_10250_new_10284_use_dense_10388)
                        ___D_reached_10250_new_10284_est_10395 = glam_release!(___D_reached_10250_new_10284_est_10395, glam_args)
                        ___D_reached_10250_new_10284_size_10389 = glam_release!(___D_reached_10250_new_10284_size_10389, glam_args)
                        ___D_reached_10250_new_10284_size_10390 = glam_release!(___D_reached_10250_new_10284_size_10390, glam_args)
                        ___active_10263_alt_10353_size_10391 = glam_release!(___active_10263_alt_10353_size_10391, glam_args)
                        ___active_10263_alt_10353_stored_10392 = glam_release!(___active_10263_alt_10353_stored_10392, glam_args)
                        __G_L_10231_size_10393 = glam_release!(__G_L_10231_size_10393, glam_args)
                        if ___D_reached_10250_new_10284_use_dense_10388[]
                            ___D_reached_10250_new_10284_nnz_count_10374 = glam_release!(___D_reached_10250_new_10284_nnz_count_10374, glam_args)
                            __D_reached_10250_new_10284 = glam_release!(__D_reached_10250_new_10284, glam_args)
                            __D_reached_10250_new_10284 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_10263_alt_10353, 0), finch_size(_G_L_10231, 1), ))
                            ___D_reached_10250_new_10284_nnz_count_10374 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            ____D_reached_10250_new_10284_nnz_count_10374_local_13019 = Finch.Scalar{0, Int64}(0)
                            (___D_reached_10250_new_10284_alt_10370, __D_bucket_10228_prev_10262, __D_reached_10250_new_10284, __G_L_10231_stored_10381, __G_L_10231_stored_10394, __active_10263_alt_10353, _D_reached_10250, _G_H_10234, _G_L_10231, _active_10263, _bucket_10246, _delta_10226, _hi_10249, _lo_10248, _start_10227, D, ___D_reached_10250_new_10284_nnz_count_10374, ) = kernel_6a8e054c5530470c846cb85adbf396e9(__active_10263_alt_10353, _G_L_10231, ___D_reached_10250_new_10284_alt_10370, __D_bucket_10228_prev_10262, __G_L_10231_stored_10381, __G_L_10231_stored_10394, _D_reached_10250, _G_H_10234, _active_10263, _bucket_10246, _delta_10226, _hi_10249, _lo_10248, _start_10227, D, __D_reached_10250_new_10284, ___D_reached_10250_new_10284_nnz_count_10374, ____D_reached_10250_new_10284_nnz_count_10374_local_13019, finch_size(__active_10263_alt_10353, 0), finch_size(__active_10263_alt_10353, 1), finch_size(_G_L_10231, 1))
                            ____D_reached_10250_new_10284_nnz_count_10374_local_13019 = glam_release!(____D_reached_10250_new_10284_nnz_count_10374_local_13019, glam_args)
                            ___D_reached_10250_new_10284_use_dense_10388 = glam_release!(___D_reached_10250_new_10284_use_dense_10388, glam_args)
                            ___D_reached_10250_new_10284_stored_10396 = glam_nnz(__D_reached_10250_new_10284, ___D_reached_10250_new_10284_nnz_count_10374, 0)
                            ___D_reached_10250_new_10284_stored_10397 = glam_nnz(__D_reached_10250_new_10284, ___D_reached_10250_new_10284_nnz_count_10374, 1)
                            ___D_reached_10250_new_10284_size_10398 = glam_size(__D_reached_10250_new_10284, 0)
                            ___D_reached_10250_new_10284_size_10399 = glam_size(__D_reached_10250_new_10284, 1)
                            ___D_reached_10250_new_10284_use_dense_10388 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            ___D_reached_10250_new_10284_to_sparse_10400 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (___D_reached_10250_new_10284_alt_10370, ___D_reached_10250_new_10284_to_sparse_10400, ___D_reached_10250_new_10284_use_dense_10388, __D_bucket_10228_prev_10262, __D_reached_10250_new_10284, __G_L_10231_stored_10381, __G_L_10231_stored_10394, __active_10263_alt_10353, _D_reached_10250, _G_H_10234, _G_L_10231, _active_10263, _bucket_10246, _delta_10226, _hi_10249, _lo_10248, _start_10227, D, ) = kernel_3424ce5f3052403fb0c60dad23551cc8(___D_reached_10250_new_10284_stored_10396, ___D_reached_10250_new_10284_stored_10397, ___D_reached_10250_new_10284_size_10398, ___D_reached_10250_new_10284_size_10399, ___D_reached_10250_new_10284_alt_10370, __D_bucket_10228_prev_10262, __D_reached_10250_new_10284, __G_L_10231_stored_10381, __G_L_10231_stored_10394, __active_10263_alt_10353, _D_reached_10250, _G_H_10234, _G_L_10231, _active_10263, _bucket_10246, _delta_10226, _hi_10249, _lo_10248, _start_10227, D, ___D_reached_10250_new_10284_use_dense_10388, ___D_reached_10250_new_10284_to_sparse_10400)
                            ___D_reached_10250_new_10284_size_10398 = glam_release!(___D_reached_10250_new_10284_size_10398, glam_args)
                            ___D_reached_10250_new_10284_size_10399 = glam_release!(___D_reached_10250_new_10284_size_10399, glam_args)
                            ___D_reached_10250_new_10284_stored_10396 = glam_release!(___D_reached_10250_new_10284_stored_10396, glam_args)
                            ___D_reached_10250_new_10284_stored_10397 = glam_release!(___D_reached_10250_new_10284_stored_10397, glam_args)
                            if ___D_reached_10250_new_10284_to_sparse_10400[]
                                ___D_reached_10250_new_10284_to_sparse_10400 = glam_release!(___D_reached_10250_new_10284_to_sparse_10400, glam_args)
                                ___D_reached_10250_new_10284_alt_10370 = glam_release!(___D_reached_10250_new_10284_alt_10370, glam_args)
                                ___D_reached_10250_new_10284_alt_10370 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_reached_10250_new_10284, 0), finch_size(__D_reached_10250_new_10284, 1), ))
                                (___D_reached_10250_new_10284_alt_10370, ___D_reached_10250_new_10284_use_dense_10388, __D_bucket_10228_prev_10262, __D_reached_10250_new_10284, __G_L_10231_stored_10381, __G_L_10231_stored_10394, __active_10263_alt_10353, _D_reached_10250, _G_H_10234, _G_L_10231, _active_10263, _bucket_10246, _delta_10226, _hi_10249, _lo_10248, _start_10227, D, ) = kernel_c5444ffd8042444e83b4148e4ae185a9(__D_reached_10250_new_10284, ___D_reached_10250_new_10284_use_dense_10388, __D_bucket_10228_prev_10262, __G_L_10231_stored_10381, __G_L_10231_stored_10394, __active_10263_alt_10353, _D_reached_10250, _G_H_10234, _G_L_10231, _active_10263, _bucket_10246, _delta_10226, _hi_10249, _lo_10248, _start_10227, D, ___D_reached_10250_new_10284_alt_10370, finch_size(__D_reached_10250_new_10284, 0), finch_size(__D_reached_10250_new_10284, 1))
                            else
                                ___D_reached_10250_new_10284_to_sparse_10400 = glam_release!(___D_reached_10250_new_10284_to_sparse_10400, glam_args)
                            end
                        else
                            ___D_reached_10250_new_10284_alt_10370 = glam_release!(___D_reached_10250_new_10284_alt_10370, glam_args)
                            ___D_reached_10250_new_10284_alt_10370 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__active_10263_alt_10353, 0), finch_size(_G_L_10231, 1), ))
                            (___D_reached_10250_new_10284_alt_10370, ___D_reached_10250_new_10284_use_dense_10388, __D_bucket_10228_prev_10262, __D_reached_10250_new_10284, __G_L_10231_stored_10381, __G_L_10231_stored_10394, __active_10263_alt_10353, _D_reached_10250, _G_H_10234, _G_L_10231, _active_10263, _bucket_10246, _delta_10226, _hi_10249, _lo_10248, _start_10227, D, ) = kernel_d6a939036e1446b59667d970f169433d(__active_10263_alt_10353, _G_L_10231, ___D_reached_10250_new_10284_use_dense_10388, __D_bucket_10228_prev_10262, __D_reached_10250_new_10284, __G_L_10231_stored_10381, __G_L_10231_stored_10394, _D_reached_10250, _G_H_10234, _active_10263, _bucket_10246, _delta_10226, _hi_10249, _lo_10248, _start_10227, D, ___D_reached_10250_new_10284_alt_10370, finch_size(__active_10263_alt_10353, 0), finch_size(__active_10263_alt_10353, 1), finch_size(_G_L_10231, 1))
                        end
                        ___D_reached_10250_new_10284_in_dense_10373 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___D_reached_10250_new_10284_alt_10370, ___D_reached_10250_new_10284_in_dense_10373, __D_bucket_10228_prev_10262, __D_reached_10250_new_10284, __G_L_10231_stored_10381, __G_L_10231_stored_10394, __active_10263_alt_10353, _D_reached_10250, _G_H_10234, _G_L_10231, _active_10263, _bucket_10246, _delta_10226, _hi_10249, _lo_10248, _start_10227, D, ) = kernel_17c16a7a12a2400ca0cacec02c5be251(___D_reached_10250_new_10284_use_dense_10388, ___D_reached_10250_new_10284_alt_10370, __D_bucket_10228_prev_10262, __D_reached_10250_new_10284, __G_L_10231_stored_10381, __G_L_10231_stored_10394, __active_10263_alt_10353, _D_reached_10250, _G_H_10234, _G_L_10231, _active_10263, _bucket_10246, _delta_10226, _hi_10249, _lo_10248, _start_10227, D, ___D_reached_10250_new_10284_in_dense_10373)
                        ___D_reached_10250_new_10284_use_dense_10388 = glam_release!(___D_reached_10250_new_10284_use_dense_10388, glam_args)
                    end
                    if ___D_reached_10250_new_10284_in_dense_10373[]
                        (___D_reached_10250_new_10284_alt_10370, ___D_reached_10250_new_10284_in_dense_10373, __D_bucket_10228_prev_10262, __D_reached_10250_new_10284, __G_L_10231_stored_10381, __G_L_10231_stored_10394, __active_10263_alt_10353, _D_reached_10250, _G_H_10234, _G_L_10231, _active_10263, _bucket_10246, _delta_10226, _hi_10249, _lo_10248, _start_10227, D, ) = kernel_8b97a94f5fd146f182fc77a0247af6f6(D, __D_reached_10250_new_10284, ___D_reached_10250_new_10284_alt_10370, ___D_reached_10250_new_10284_in_dense_10373, __D_bucket_10228_prev_10262, __G_L_10231_stored_10381, __G_L_10231_stored_10394, __active_10263_alt_10353, _D_reached_10250, _G_H_10234, _G_L_10231, _active_10263, _bucket_10246, _delta_10226, _hi_10249, _lo_10248, _start_10227, finch_size(D, 0), finch_size(D, 1))
                        __active_10263_size_10359 = glam_size(_active_10263, 0)
                        __active_10263_size_10360 = glam_size(_active_10263, 1)
                        ___D_reached_10250_new_10284_stored_10361 = glam_nnz(__D_reached_10250_new_10284, ___D_reached_10250_new_10284_nnz_count_10374, 0)
                        ___D_reached_10250_new_10284_stored_10362 = glam_nnz(__D_reached_10250_new_10284, ___D_reached_10250_new_10284_nnz_count_10374, 1)
                        __active_10263_est_10363 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        __active_10263_use_dense_10358 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___D_reached_10250_new_10284_alt_10370, ___D_reached_10250_new_10284_in_dense_10373, __D_bucket_10228_prev_10262, __D_reached_10250_new_10284, __G_L_10231_stored_10381, __G_L_10231_stored_10394, __active_10263_alt_10353, __active_10263_use_dense_10358, _D_reached_10250, _G_H_10234, _G_L_10231, _active_10263, _bucket_10246, _delta_10226, _hi_10249, _lo_10248, _start_10227, D, ) = kernel_1db28e612ab040bca4def295241b55b9(___D_reached_10250_new_10284_stored_10361, ___D_reached_10250_new_10284_stored_10362, __active_10263_size_10359, __active_10263_size_10360, ___D_reached_10250_new_10284_alt_10370, ___D_reached_10250_new_10284_in_dense_10373, __D_bucket_10228_prev_10262, __D_reached_10250_new_10284, __G_L_10231_stored_10381, __G_L_10231_stored_10394, __active_10263_alt_10353, _D_reached_10250, _G_H_10234, _G_L_10231, _active_10263, _bucket_10246, _delta_10226, _hi_10249, _lo_10248, _start_10227, D, __active_10263_est_10363, __active_10263_use_dense_10358)
                        ___D_reached_10250_new_10284_stored_10361 = glam_release!(___D_reached_10250_new_10284_stored_10361, glam_args)
                        ___D_reached_10250_new_10284_stored_10362 = glam_release!(___D_reached_10250_new_10284_stored_10362, glam_args)
                        __active_10263_est_10363 = glam_release!(__active_10263_est_10363, glam_args)
                        __active_10263_size_10359 = glam_release!(__active_10263_size_10359, glam_args)
                        __active_10263_size_10360 = glam_release!(__active_10263_size_10360, glam_args)
                        if __active_10263_use_dense_10358[]
                            __active_10263_nnz_count_10357 = glam_release!(__active_10263_nnz_count_10357, glam_args)
                            _active_10263 = glam_release!(_active_10263, glam_args)
                            _active_10263 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__D_reached_10250_new_10284, 0), finch_size(__D_reached_10250_new_10284, 1), ))
                            __active_10263_nnz_count_10357 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            __lo_10248_local_13531 = Finch.Scalar{0.0, Float64}(0.0)
                            __hi_10249_local_13534 = Finch.Scalar{0.0, Float64}(0.0)
                            ___active_10263_nnz_count_10357_local_13537 = Finch.Scalar{0, Int64}(0)
                            (___D_reached_10250_new_10284_alt_10370, ___D_reached_10250_new_10284_in_dense_10373, __D_bucket_10228_prev_10262, __D_reached_10250_new_10284, __G_L_10231_stored_10381, __G_L_10231_stored_10394, __active_10263_alt_10353, _D_reached_10250, _G_H_10234, _G_L_10231, _active_10263, _bucket_10246, _delta_10226, _hi_10249, _lo_10248, _start_10227, D, __active_10263_nnz_count_10357, ) = kernel_844e0c359808415fa0d85279e312c047(__D_reached_10250_new_10284, __D_bucket_10228_prev_10262, D, _lo_10248, _hi_10249, ___D_reached_10250_new_10284_alt_10370, ___D_reached_10250_new_10284_in_dense_10373, __G_L_10231_stored_10381, __G_L_10231_stored_10394, __active_10263_alt_10353, _D_reached_10250, _G_H_10234, _G_L_10231, _bucket_10246, _delta_10226, _start_10227, _active_10263, __active_10263_nnz_count_10357, __lo_10248_local_13531, __hi_10249_local_13534, ___active_10263_nnz_count_10357_local_13537, finch_size(__D_reached_10250_new_10284, 0), finch_size(__D_reached_10250_new_10284, 1))
                            ___active_10263_nnz_count_10357_local_13537 = glam_release!(___active_10263_nnz_count_10357_local_13537, glam_args)
                            __active_10263_use_dense_10358 = glam_release!(__active_10263_use_dense_10358, glam_args)
                            __hi_10249_local_13534 = glam_release!(__hi_10249_local_13534, glam_args)
                            __lo_10248_local_13531 = glam_release!(__lo_10248_local_13531, glam_args)
                            __active_10263_stored_10364 = glam_nnz(_active_10263, __active_10263_nnz_count_10357, 0)
                            __active_10263_stored_10365 = glam_nnz(_active_10263, __active_10263_nnz_count_10357, 1)
                            __active_10263_size_10366 = glam_size(_active_10263, 0)
                            __active_10263_size_10367 = glam_size(_active_10263, 1)
                            __active_10263_use_dense_10358 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            __active_10263_to_sparse_10368 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (___D_reached_10250_new_10284_alt_10370, ___D_reached_10250_new_10284_in_dense_10373, __D_bucket_10228_prev_10262, __D_reached_10250_new_10284, __G_L_10231_stored_10381, __G_L_10231_stored_10394, __active_10263_alt_10353, __active_10263_to_sparse_10368, __active_10263_use_dense_10358, _D_reached_10250, _G_H_10234, _G_L_10231, _active_10263, _bucket_10246, _delta_10226, _hi_10249, _lo_10248, _start_10227, D, ) = kernel_9808a25e24ed45508bfc346c5e4f80cb(__active_10263_stored_10364, __active_10263_stored_10365, __active_10263_size_10366, __active_10263_size_10367, ___D_reached_10250_new_10284_alt_10370, ___D_reached_10250_new_10284_in_dense_10373, __D_bucket_10228_prev_10262, __D_reached_10250_new_10284, __G_L_10231_stored_10381, __G_L_10231_stored_10394, __active_10263_alt_10353, _D_reached_10250, _G_H_10234, _G_L_10231, _active_10263, _bucket_10246, _delta_10226, _hi_10249, _lo_10248, _start_10227, D, __active_10263_use_dense_10358, __active_10263_to_sparse_10368)
                            __active_10263_size_10366 = glam_release!(__active_10263_size_10366, glam_args)
                            __active_10263_size_10367 = glam_release!(__active_10263_size_10367, glam_args)
                            __active_10263_stored_10364 = glam_release!(__active_10263_stored_10364, glam_args)
                            __active_10263_stored_10365 = glam_release!(__active_10263_stored_10365, glam_args)
                            if __active_10263_to_sparse_10368[]
                                __active_10263_to_sparse_10368 = glam_release!(__active_10263_to_sparse_10368, glam_args)
                                __active_10263_alt_10353 = glam_release!(__active_10263_alt_10353, glam_args)
                                __active_10263_alt_10353 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_10263, 0), finch_size(_active_10263, 1), ))
                                (___D_reached_10250_new_10284_alt_10370, ___D_reached_10250_new_10284_in_dense_10373, __D_bucket_10228_prev_10262, __D_reached_10250_new_10284, __G_L_10231_stored_10381, __G_L_10231_stored_10394, __active_10263_alt_10353, __active_10263_use_dense_10358, _D_reached_10250, _G_H_10234, _G_L_10231, _active_10263, _bucket_10246, _delta_10226, _hi_10249, _lo_10248, _start_10227, D, ) = kernel_92db5805dfb24bd095784f176e2c3bb7(_active_10263, ___D_reached_10250_new_10284_alt_10370, ___D_reached_10250_new_10284_in_dense_10373, __D_bucket_10228_prev_10262, __D_reached_10250_new_10284, __G_L_10231_stored_10381, __G_L_10231_stored_10394, __active_10263_use_dense_10358, _D_reached_10250, _G_H_10234, _G_L_10231, _bucket_10246, _delta_10226, _hi_10249, _lo_10248, _start_10227, D, __active_10263_alt_10353, finch_size(_active_10263, 0), finch_size(_active_10263, 1))
                            else
                                __active_10263_to_sparse_10368 = glam_release!(__active_10263_to_sparse_10368, glam_args)
                            end
                        else
                            __active_10263_alt_10353 = glam_release!(__active_10263_alt_10353, glam_args)
                            __active_10263_alt_10353 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_reached_10250_new_10284, 0), finch_size(__D_reached_10250_new_10284, 1), ))
                            __lo_10248_local_13596 = Finch.Scalar{0.0, Float64}(0.0)
                            __hi_10249_local_13599 = Finch.Scalar{0.0, Float64}(0.0)
                            (___D_reached_10250_new_10284_alt_10370, ___D_reached_10250_new_10284_in_dense_10373, __D_bucket_10228_prev_10262, __D_reached_10250_new_10284, __G_L_10231_stored_10381, __G_L_10231_stored_10394, __active_10263_alt_10353, __active_10263_use_dense_10358, _D_reached_10250, _G_H_10234, _G_L_10231, _active_10263, _bucket_10246, _delta_10226, _hi_10249, _lo_10248, _start_10227, D, ) = kernel_b102a02fa29446639a0361b638589a19(__D_reached_10250_new_10284, __D_bucket_10228_prev_10262, D, _lo_10248, _hi_10249, ___D_reached_10250_new_10284_alt_10370, ___D_reached_10250_new_10284_in_dense_10373, __G_L_10231_stored_10381, __G_L_10231_stored_10394, __active_10263_use_dense_10358, _D_reached_10250, _G_H_10234, _G_L_10231, _active_10263, _bucket_10246, _delta_10226, _start_10227, __active_10263_alt_10353, __lo_10248_local_13596, __hi_10249_local_13599, finch_size(__D_reached_10250_new_10284, 0), finch_size(__D_reached_10250_new_10284, 1))
                            __hi_10249_local_13599 = glam_release!(__hi_10249_local_13599, glam_args)
                            __lo_10248_local_13596 = glam_release!(__lo_10248_local_13596, glam_args)
                        end
                    else
                        (___D_reached_10250_new_10284_alt_10370, ___D_reached_10250_new_10284_in_dense_10373, __D_bucket_10228_prev_10262, __D_reached_10250_new_10284, __G_L_10231_stored_10381, __G_L_10231_stored_10394, __active_10263_alt_10353, _D_reached_10250, _G_H_10234, _G_L_10231, _active_10263, _bucket_10246, _delta_10226, _hi_10249, _lo_10248, _start_10227, D, ) = kernel_6b3aae91a8b941c7b6aa570bb1bf47a8(D, ___D_reached_10250_new_10284_alt_10370, ___D_reached_10250_new_10284_in_dense_10373, __D_bucket_10228_prev_10262, __D_reached_10250_new_10284, __G_L_10231_stored_10381, __G_L_10231_stored_10394, __active_10263_alt_10353, _D_reached_10250, _G_H_10234, _G_L_10231, _active_10263, _bucket_10246, _delta_10226, _hi_10249, _lo_10248, _start_10227, finch_size(D, 0), finch_size(D, 1))
                        __active_10263_size_10359 = glam_size(_active_10263, 0)
                        __active_10263_size_10360 = glam_size(_active_10263, 1)
                        ___D_reached_10250_new_10284_stored_10361 = glam_dimension_size(___D_reached_10250_new_10284_alt_10370, 0)
                        ___D_reached_10250_new_10284_stored_10362 = glam_dimension_size(___D_reached_10250_new_10284_alt_10370, 1)
                        __active_10263_est_10363 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        __active_10263_use_dense_10358 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___D_reached_10250_new_10284_alt_10370, ___D_reached_10250_new_10284_in_dense_10373, __D_bucket_10228_prev_10262, __D_reached_10250_new_10284, __G_L_10231_stored_10381, __G_L_10231_stored_10394, __active_10263_alt_10353, __active_10263_use_dense_10358, _D_reached_10250, _G_H_10234, _G_L_10231, _active_10263, _bucket_10246, _delta_10226, _hi_10249, _lo_10248, _start_10227, D, ) = kernel_1db28e612ab040bca4def295241b55b9(___D_reached_10250_new_10284_stored_10361, ___D_reached_10250_new_10284_stored_10362, __active_10263_size_10359, __active_10263_size_10360, ___D_reached_10250_new_10284_alt_10370, ___D_reached_10250_new_10284_in_dense_10373, __D_bucket_10228_prev_10262, __D_reached_10250_new_10284, __G_L_10231_stored_10381, __G_L_10231_stored_10394, __active_10263_alt_10353, _D_reached_10250, _G_H_10234, _G_L_10231, _active_10263, _bucket_10246, _delta_10226, _hi_10249, _lo_10248, _start_10227, D, __active_10263_est_10363, __active_10263_use_dense_10358)
                        ___D_reached_10250_new_10284_stored_10361 = glam_release!(___D_reached_10250_new_10284_stored_10361, glam_args)
                        ___D_reached_10250_new_10284_stored_10362 = glam_release!(___D_reached_10250_new_10284_stored_10362, glam_args)
                        __active_10263_est_10363 = glam_release!(__active_10263_est_10363, glam_args)
                        __active_10263_size_10359 = glam_release!(__active_10263_size_10359, glam_args)
                        __active_10263_size_10360 = glam_release!(__active_10263_size_10360, glam_args)
                        if __active_10263_use_dense_10358[]
                            __active_10263_nnz_count_10357 = glam_release!(__active_10263_nnz_count_10357, glam_args)
                            _active_10263 = glam_release!(_active_10263, glam_args)
                            _active_10263 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(___D_reached_10250_new_10284_alt_10370, 0), finch_size(___D_reached_10250_new_10284_alt_10370, 1), ))
                            __active_10263_nnz_count_10357 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            __lo_10248_local_13842 = Finch.Scalar{0.0, Float64}(0.0)
                            __hi_10249_local_13845 = Finch.Scalar{0.0, Float64}(0.0)
                            ___active_10263_nnz_count_10357_local_13848 = Finch.Scalar{0, Int64}(0)
                            (___D_reached_10250_new_10284_alt_10370, ___D_reached_10250_new_10284_in_dense_10373, __D_bucket_10228_prev_10262, __D_reached_10250_new_10284, __G_L_10231_stored_10381, __G_L_10231_stored_10394, __active_10263_alt_10353, _D_reached_10250, _G_H_10234, _G_L_10231, _active_10263, _bucket_10246, _delta_10226, _hi_10249, _lo_10248, _start_10227, D, __active_10263_nnz_count_10357, ) = kernel_0a5035299e4b45f086e2023e05082013(___D_reached_10250_new_10284_alt_10370, __D_bucket_10228_prev_10262, D, _lo_10248, _hi_10249, ___D_reached_10250_new_10284_in_dense_10373, __D_reached_10250_new_10284, __G_L_10231_stored_10381, __G_L_10231_stored_10394, __active_10263_alt_10353, _D_reached_10250, _G_H_10234, _G_L_10231, _bucket_10246, _delta_10226, _start_10227, _active_10263, __active_10263_nnz_count_10357, __lo_10248_local_13842, __hi_10249_local_13845, ___active_10263_nnz_count_10357_local_13848, finch_size(___D_reached_10250_new_10284_alt_10370, 0), finch_size(___D_reached_10250_new_10284_alt_10370, 1))
                            ___active_10263_nnz_count_10357_local_13848 = glam_release!(___active_10263_nnz_count_10357_local_13848, glam_args)
                            __active_10263_use_dense_10358 = glam_release!(__active_10263_use_dense_10358, glam_args)
                            __hi_10249_local_13845 = glam_release!(__hi_10249_local_13845, glam_args)
                            __lo_10248_local_13842 = glam_release!(__lo_10248_local_13842, glam_args)
                            __active_10263_stored_10364 = glam_nnz(_active_10263, __active_10263_nnz_count_10357, 0)
                            __active_10263_stored_10365 = glam_nnz(_active_10263, __active_10263_nnz_count_10357, 1)
                            __active_10263_size_10366 = glam_size(_active_10263, 0)
                            __active_10263_size_10367 = glam_size(_active_10263, 1)
                            __active_10263_use_dense_10358 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            __active_10263_to_sparse_10368 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (___D_reached_10250_new_10284_alt_10370, ___D_reached_10250_new_10284_in_dense_10373, __D_bucket_10228_prev_10262, __D_reached_10250_new_10284, __G_L_10231_stored_10381, __G_L_10231_stored_10394, __active_10263_alt_10353, __active_10263_to_sparse_10368, __active_10263_use_dense_10358, _D_reached_10250, _G_H_10234, _G_L_10231, _active_10263, _bucket_10246, _delta_10226, _hi_10249, _lo_10248, _start_10227, D, ) = kernel_9808a25e24ed45508bfc346c5e4f80cb(__active_10263_stored_10364, __active_10263_stored_10365, __active_10263_size_10366, __active_10263_size_10367, ___D_reached_10250_new_10284_alt_10370, ___D_reached_10250_new_10284_in_dense_10373, __D_bucket_10228_prev_10262, __D_reached_10250_new_10284, __G_L_10231_stored_10381, __G_L_10231_stored_10394, __active_10263_alt_10353, _D_reached_10250, _G_H_10234, _G_L_10231, _active_10263, _bucket_10246, _delta_10226, _hi_10249, _lo_10248, _start_10227, D, __active_10263_use_dense_10358, __active_10263_to_sparse_10368)
                            __active_10263_size_10366 = glam_release!(__active_10263_size_10366, glam_args)
                            __active_10263_size_10367 = glam_release!(__active_10263_size_10367, glam_args)
                            __active_10263_stored_10364 = glam_release!(__active_10263_stored_10364, glam_args)
                            __active_10263_stored_10365 = glam_release!(__active_10263_stored_10365, glam_args)
                            if __active_10263_to_sparse_10368[]
                                __active_10263_to_sparse_10368 = glam_release!(__active_10263_to_sparse_10368, glam_args)
                                __active_10263_alt_10353 = glam_release!(__active_10263_alt_10353, glam_args)
                                __active_10263_alt_10353 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_10263, 0), finch_size(_active_10263, 1), ))
                                (___D_reached_10250_new_10284_alt_10370, ___D_reached_10250_new_10284_in_dense_10373, __D_bucket_10228_prev_10262, __D_reached_10250_new_10284, __G_L_10231_stored_10381, __G_L_10231_stored_10394, __active_10263_alt_10353, __active_10263_use_dense_10358, _D_reached_10250, _G_H_10234, _G_L_10231, _active_10263, _bucket_10246, _delta_10226, _hi_10249, _lo_10248, _start_10227, D, ) = kernel_92db5805dfb24bd095784f176e2c3bb7(_active_10263, ___D_reached_10250_new_10284_alt_10370, ___D_reached_10250_new_10284_in_dense_10373, __D_bucket_10228_prev_10262, __D_reached_10250_new_10284, __G_L_10231_stored_10381, __G_L_10231_stored_10394, __active_10263_use_dense_10358, _D_reached_10250, _G_H_10234, _G_L_10231, _bucket_10246, _delta_10226, _hi_10249, _lo_10248, _start_10227, D, __active_10263_alt_10353, finch_size(_active_10263, 0), finch_size(_active_10263, 1))
                            else
                                __active_10263_to_sparse_10368 = glam_release!(__active_10263_to_sparse_10368, glam_args)
                            end
                        else
                            __active_10263_alt_10353 = glam_release!(__active_10263_alt_10353, glam_args)
                            __active_10263_alt_10353 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(___D_reached_10250_new_10284_alt_10370, 0), finch_size(___D_reached_10250_new_10284_alt_10370, 1), ))
                            __lo_10248_local_13907 = Finch.Scalar{0.0, Float64}(0.0)
                            __hi_10249_local_13910 = Finch.Scalar{0.0, Float64}(0.0)
                            (___D_reached_10250_new_10284_alt_10370, ___D_reached_10250_new_10284_in_dense_10373, __D_bucket_10228_prev_10262, __D_reached_10250_new_10284, __G_L_10231_stored_10381, __G_L_10231_stored_10394, __active_10263_alt_10353, __active_10263_use_dense_10358, _D_reached_10250, _G_H_10234, _G_L_10231, _active_10263, _bucket_10246, _delta_10226, _hi_10249, _lo_10248, _start_10227, D, ) = kernel_82d1fb0092e446579e5a4f2fa43bd5ef(___D_reached_10250_new_10284_alt_10370, __D_bucket_10228_prev_10262, D, _lo_10248, _hi_10249, ___D_reached_10250_new_10284_in_dense_10373, __D_reached_10250_new_10284, __G_L_10231_stored_10381, __G_L_10231_stored_10394, __active_10263_use_dense_10358, _D_reached_10250, _G_H_10234, _G_L_10231, _active_10263, _bucket_10246, _delta_10226, _start_10227, __active_10263_alt_10353, __lo_10248_local_13907, __hi_10249_local_13910, finch_size(___D_reached_10250_new_10284_alt_10370, 0), finch_size(___D_reached_10250_new_10284_alt_10370, 1))
                            __hi_10249_local_13910 = glam_release!(__hi_10249_local_13910, glam_args)
                            __lo_10248_local_13907 = glam_release!(__lo_10248_local_13907, glam_args)
                        end
                    end
                    __active_10263_in_dense_10356 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (___D_reached_10250_new_10284_alt_10370, ___D_reached_10250_new_10284_in_dense_10373, __D_bucket_10228_prev_10262, __D_reached_10250_new_10284, __G_L_10231_stored_10381, __G_L_10231_stored_10394, __active_10263_alt_10353, __active_10263_in_dense_10356, __active_10263_use_dense_10358, _D_reached_10250, _G_H_10234, _G_L_10231, _active_10263, _bucket_10246, _delta_10226, _hi_10249, _lo_10248, _start_10227, D, ) = kernel_d69aad79aa7a497090e5252b99a693b8(__active_10263_use_dense_10358, ___D_reached_10250_new_10284_alt_10370, ___D_reached_10250_new_10284_in_dense_10373, __D_bucket_10228_prev_10262, __D_reached_10250_new_10284, __G_L_10231_stored_10381, __G_L_10231_stored_10394, __active_10263_alt_10353, _D_reached_10250, _G_H_10234, _G_L_10231, _active_10263, _bucket_10246, _delta_10226, _hi_10249, _lo_10248, _start_10227, D, __active_10263_in_dense_10356)
                    if __active_10263_use_dense_10358[]
                        __active_10263_use_dense_10358 = glam_release!(__active_10263_use_dense_10358, glam_args)
                        _changed_10285 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __lo_10248_local_14093 = Finch.Scalar{0.0, Float64}(0.0)
                        __hi_10249_local_14096 = Finch.Scalar{0.0, Float64}(0.0)
                        __changed_10285_local_14099 = Finch.Scalar{false, Bool}(false)
                        (___D_reached_10250_new_10284_alt_10370, ___D_reached_10250_new_10284_in_dense_10373, __D_bucket_10228_prev_10262, __D_reached_10250_new_10284, __G_L_10231_stored_10381, __G_L_10231_stored_10394, __active_10263_alt_10353, __active_10263_in_dense_10356, _D_reached_10250, _G_H_10234, _G_L_10231, _active_10263, _bucket_10246, _changed_10285, _delta_10226, _hi_10249, _lo_10248, _start_10227, D, ) = kernel_08080e07a14a460fb622d4d101a84c92(_active_10263, D, _lo_10248, _hi_10249, __D_bucket_10228_prev_10262, ___D_reached_10250_new_10284_alt_10370, ___D_reached_10250_new_10284_in_dense_10373, __D_reached_10250_new_10284, __G_L_10231_stored_10381, __G_L_10231_stored_10394, __active_10263_alt_10353, __active_10263_in_dense_10356, _D_reached_10250, _G_H_10234, _G_L_10231, _bucket_10246, _delta_10226, _start_10227, _changed_10285, __lo_10248_local_14093, __hi_10249_local_14096, __changed_10285_local_14099, finch_size(_active_10263, 0), finch_size(_active_10263, 1))
                        __changed_10285_local_14099 = glam_release!(__changed_10285_local_14099, glam_args)
                        __hi_10249_local_14096 = glam_release!(__hi_10249_local_14096, glam_args)
                        __lo_10248_local_14093 = glam_release!(__lo_10248_local_14093, glam_args)
                    else
                        __active_10263_use_dense_10358 = glam_release!(__active_10263_use_dense_10358, glam_args)
                        _changed_10285 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __lo_10248_local_14162 = Finch.Scalar{0.0, Float64}(0.0)
                        __hi_10249_local_14165 = Finch.Scalar{0.0, Float64}(0.0)
                        __changed_10285_local_14168 = Finch.Scalar{false, Bool}(false)
                        (___D_reached_10250_new_10284_alt_10370, ___D_reached_10250_new_10284_in_dense_10373, __D_bucket_10228_prev_10262, __D_reached_10250_new_10284, __G_L_10231_stored_10381, __G_L_10231_stored_10394, __active_10263_alt_10353, __active_10263_in_dense_10356, _D_reached_10250, _G_H_10234, _G_L_10231, _active_10263, _bucket_10246, _changed_10285, _delta_10226, _hi_10249, _lo_10248, _start_10227, D, ) = kernel_6cf9a828f3c746a2ad826ca402bde4bb(__active_10263_alt_10353, D, _lo_10248, _hi_10249, __D_bucket_10228_prev_10262, ___D_reached_10250_new_10284_alt_10370, ___D_reached_10250_new_10284_in_dense_10373, __D_reached_10250_new_10284, __G_L_10231_stored_10381, __G_L_10231_stored_10394, __active_10263_in_dense_10356, _D_reached_10250, _G_H_10234, _G_L_10231, _active_10263, _bucket_10246, _delta_10226, _start_10227, _changed_10285, __lo_10248_local_14162, __hi_10249_local_14165, __changed_10285_local_14168, finch_size(__active_10263_alt_10353, 0), finch_size(__active_10263_alt_10353, 1))
                        __changed_10285_local_14168 = glam_release!(__changed_10285_local_14168, glam_args)
                        __hi_10249_local_14165 = glam_release!(__hi_10249_local_14165, glam_args)
                        __lo_10248_local_14162 = glam_release!(__lo_10248_local_14162, glam_args)
                    end
                end
                _changed_10285 = glam_release!(_changed_10285, glam_args)
                __active_10263_in_alt_10369 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (___D_reached_10250_new_10284_in_dense_10373, __active_10263_in_alt_10369, _D_reached_10250, _G_H_10234, _G_L_10231, _bucket_10246, _delta_10226, _hi_10249, _lo_10248, _start_10227, D, ) = kernel_4bcc80542706408b8729b4f59a4b3885(__active_10263_in_dense_10356, ___D_reached_10250_new_10284_in_dense_10373, _D_reached_10250, _G_H_10234, _G_L_10231, _bucket_10246, _delta_10226, _hi_10249, _lo_10248, _start_10227, D, __active_10263_in_alt_10369)
                ___D_reached_10250_new_10284_alt_10370 = glam_release!(___D_reached_10250_new_10284_alt_10370, glam_args)
                ___D_reached_10250_new_10284_nnz_count_10374 = glam_release!(___D_reached_10250_new_10284_nnz_count_10374, glam_args)
                __D_bucket_10228_prev_10262 = glam_release!(__D_bucket_10228_prev_10262, glam_args)
                __D_reached_10250_new_10284 = glam_release!(__D_reached_10250_new_10284, glam_args)
                __G_L_10231_stored_10381 = glam_release!(__G_L_10231_stored_10381, glam_args)
                __G_L_10231_stored_10394 = glam_release!(__G_L_10231_stored_10394, glam_args)
                __active_10263_alt_10353 = glam_release!(__active_10263_alt_10353, glam_args)
                __active_10263_in_dense_10356 = glam_release!(__active_10263_in_dense_10356, glam_args)
                __active_10263_nnz_count_10357 = glam_release!(__active_10263_nnz_count_10357, glam_args)
                _active_10263 = glam_release!(_active_10263, glam_args)
                if __active_10263_in_alt_10369[]
                    __active_10263_in_alt_10369 = glam_release!(__active_10263_in_alt_10369, glam_args)
                else
                    __active_10263_in_alt_10369 = glam_release!(__active_10263_in_alt_10369, glam_args)
                end
                ___D_reached_10250_new_10284_in_alt_10401 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (___D_reached_10250_new_10284_in_alt_10401, _D_reached_10250, _G_H_10234, _G_L_10231, _bucket_10246, _delta_10226, _hi_10249, _lo_10248, _start_10227, D, ) = kernel_cbddbfe8446b402799fba14dc1c9db85(___D_reached_10250_new_10284_in_dense_10373, _D_reached_10250, _G_H_10234, _G_L_10231, _bucket_10246, _delta_10226, _hi_10249, _lo_10248, _start_10227, D, ___D_reached_10250_new_10284_in_alt_10401)
                ___D_reached_10250_new_10284_in_dense_10373 = glam_release!(___D_reached_10250_new_10284_in_dense_10373, glam_args)
                if ___D_reached_10250_new_10284_in_alt_10401[]
                    ___D_reached_10250_new_10284_in_alt_10401 = glam_release!(___D_reached_10250_new_10284_in_alt_10401, glam_args)
                else
                    ___D_reached_10250_new_10284_in_alt_10401 = glam_release!(___D_reached_10250_new_10284_in_alt_10401, glam_args)
                end
                _D_bucket_10228 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                __lo_10248_local_14233 = Finch.Scalar{0.0, Float64}(0.0)
                __hi_10249_local_14236 = Finch.Scalar{0.0, Float64}(0.0)
                (_D_bucket_10228, _D_reached_10250, _G_H_10234, _G_L_10231, _bucket_10246, _delta_10226, _start_10227, D, ) = kernel_5e62d54d2843408da1cbfc3f88dfdc0a(D, _lo_10248, _hi_10249, _D_reached_10250, _G_H_10234, _G_L_10231, _bucket_10246, _delta_10226, _start_10227, _D_bucket_10228, __lo_10248_local_14233, __hi_10249_local_14236, finch_size(D, 0), finch_size(D, 1))
                __hi_10249_local_14236 = glam_release!(__hi_10249_local_14236, glam_args)
                __lo_10248_local_14233 = glam_release!(__lo_10248_local_14233, glam_args)
                _hi_10249 = glam_release!(_hi_10249, glam_args)
                _lo_10248 = glam_release!(_lo_10248, glam_args)
                _init_arg_10292 = glam_size(_D_bucket_10228, 0)
                _init_arg_10293 = glam_size(_D_bucket_10228, 1)
                __D_bucket_10228_prev_10264 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_10228, 0), finch_size(_D_bucket_10228, 1), ))
                (__D_bucket_10228_prev_10264, _D_bucket_10228, _D_reached_10250, _G_H_10234, _G_L_10231, _bucket_10246, _delta_10226, _init_arg_10292, _init_arg_10293, _start_10227, D, ) = kernel_acc8a171ed094d8b8fc0bf5453cdeaf1(_D_bucket_10228, _D_reached_10250, _G_H_10234, _G_L_10231, _bucket_10246, _delta_10226, _init_arg_10292, _init_arg_10293, _start_10227, D, __D_bucket_10228_prev_10264, finch_size(_D_bucket_10228, 0), finch_size(_D_bucket_10228, 1))
                _active_10265 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_10292[]) * Int(_init_arg_10293[]))), Int(_init_arg_10293[])), Int(_init_arg_10292[])))
                __active_10265_nnz_count_10454 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
                __active_10265_nnz_count_10454 = glam_release!(__active_10265_nnz_count_10454, glam_args)
                _D_reached_heavy_10253 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_10228, 0), finch_size(_G_H_10234, 1), ))
                _remaining_10247 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _condition_10256 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __bucket_10246_local_14328 = Finch.Scalar{0, Int64}(0)
                __start_10227_local_14331 = Finch.Scalar{Inf, Float64}(Inf)
                __delta_10226_local_14334 = Finch.Scalar{0.0, Float64}(0.0)
                __remaining_10247_local_14337 = Finch.Scalar{0, Int64}(0)
                (__D_bucket_10228_prev_10264, _D_reached_10250, _G_H_10234, _G_L_10231, _active_10265, _bucket_10246, _condition_10256, _delta_10226, _init_arg_10292, _init_arg_10293, _start_10227, D, ) = kernel_c95a4ad28bb54c56851e9d4e39bf79fb(_D_bucket_10228, _G_H_10234, D, _bucket_10246, _start_10227, _delta_10226, __D_bucket_10228_prev_10264, _D_reached_10250, _G_L_10231, _active_10265, _init_arg_10292, _init_arg_10293, _D_reached_heavy_10253, _remaining_10247, _condition_10256, __bucket_10246_local_14328, __start_10227_local_14331, __delta_10226_local_14334, __remaining_10247_local_14337, finch_size(_D_bucket_10228, 0), finch_size(_D_bucket_10228, 1), finch_size(_G_H_10234, 1))
                __bucket_10246_local_14328 = glam_release!(__bucket_10246_local_14328, glam_args)
                __delta_10226_local_14334 = glam_release!(__delta_10226_local_14334, glam_args)
                __remaining_10247_local_14337 = glam_release!(__remaining_10247_local_14337, glam_args)
                __start_10227_local_14331 = glam_release!(__start_10227_local_14331, glam_args)
                _D_bucket_10228 = glam_release!(_D_bucket_10228, glam_args)
                _D_reached_heavy_10253 = glam_release!(_D_reached_heavy_10253, glam_args)
                _remaining_10247 = glam_release!(_remaining_10247, glam_args)
                _active_10263 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_10292[]) * Int(_init_arg_10293[]))), Int(_init_arg_10293[])), Int(_init_arg_10292[])))
                _init_arg_10292 = glam_release!(_init_arg_10292, glam_args)
                _init_arg_10293 = glam_release!(_init_arg_10293, glam_args)
                __active_10263_nnz_count_10357 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
                __active_10263_nnz_count_10357 = glam_release!(__active_10263_nnz_count_10357, glam_args)
                _init_arg_10282 = glam_size(_D_reached_10250, 0)
                _init_arg_10283 = glam_size(_D_reached_10250, 1)
                _D_reached_10250 = glam_release!(_D_reached_10250, glam_args)
                __D_reached_10250_new_10276 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_10282[]) * Int(_init_arg_10283[]))), Int(_init_arg_10283[])), Int(_init_arg_10282[])))
                _init_arg_10282 = glam_release!(_init_arg_10282, glam_args)
                _init_arg_10283 = glam_release!(_init_arg_10283, glam_args)
                ___D_reached_10250_new_10276_nnz_count_10422 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
                _init_arg_10451 = glam_size(_active_10265, 0)
                _init_arg_10452 = glam_size(_active_10265, 1)
                __active_10265_alt_10450 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_10451[]) * Int(_init_arg_10452[]))), Int(_init_arg_10452[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_10451[]) + 1)), zeros(Bool, Int(_init_arg_10451[]) * Int(_init_arg_10452[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_10451[])))
                _init_arg_10451 = glam_release!(_init_arg_10451, glam_args)
                _init_arg_10452 = glam_release!(_init_arg_10452, glam_args)
                __active_10265_in_dense_10453 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_bucket_10228_prev_10264, __D_reached_10250_new_10276, __active_10265_alt_10450, __active_10265_in_dense_10453, _G_H_10234, _G_L_10231, _active_10263, _active_10265, _bucket_10246, _condition_10256, _delta_10226, _start_10227, D, ) = kernel_86465c8422254b3bab5c9b7000091e98(__D_bucket_10228_prev_10264, __D_reached_10250_new_10276, __active_10265_alt_10450, _G_H_10234, _G_L_10231, _active_10263, _active_10265, _bucket_10246, _condition_10256, _delta_10226, _start_10227, D, __active_10265_in_dense_10453)
                _init_arg_10403 = glam_size(_active_10263, 0)
                _init_arg_10404 = glam_size(_active_10263, 1)
                _active_10263 = glam_release!(_active_10263, glam_args)
                __active_10263_alt_10402 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_10403[]) * Int(_init_arg_10404[]))), Int(_init_arg_10404[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_10403[]) + 1)), zeros(Bool, Int(_init_arg_10403[]) * Int(_init_arg_10404[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_10403[])))
                _init_arg_10403 = glam_release!(_init_arg_10403, glam_args)
                _init_arg_10404 = glam_release!(_init_arg_10404, glam_args)
                _init_arg_10419 = glam_size(__D_reached_10250_new_10276, 0)
                _init_arg_10420 = glam_size(__D_reached_10250_new_10276, 1)
                ___D_reached_10250_new_10276_alt_10418 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_10419[]) * Int(_init_arg_10420[]))), Int(_init_arg_10420[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_10419[]) + 1)), zeros(Bool, Int(_init_arg_10419[]) * Int(_init_arg_10420[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_10419[])))
                _init_arg_10419 = glam_release!(_init_arg_10419, glam_args)
                _init_arg_10420 = glam_release!(_init_arg_10420, glam_args)
                __G_L_10231_stored_10429 = glam_dimension_size(_G_L_10231, 1)
                __G_L_10231_stored_10442 = glam_dimension_size(_G_L_10231, 1)
                while _condition_10256[]
                    _condition_10256 = glam_release!(_condition_10256, glam_args)
                    _lo_10248 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _hi_10249 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _active_10263 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                    __D_bucket_10228_prev_10262 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                    _changed_10277 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __active_10263_in_dense_10405 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    ___D_reached_10250_new_10276_in_dense_10421 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __active_10263_nnz_count_10357 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    __lo_10248_local_14452 = Finch.Scalar{0.0, Float64}(0.0)
                    __hi_10249_local_14455 = Finch.Scalar{0.0, Float64}(0.0)
                    ___active_10263_nnz_count_10357_local_14458 = Finch.Scalar{0, Int64}(0)
                    (___D_reached_10250_new_10276_alt_10418, ___D_reached_10250_new_10276_in_dense_10421, __D_bucket_10228_prev_10262, __D_bucket_10228_prev_10264, __D_reached_10250_new_10276, __G_L_10231_stored_10429, __G_L_10231_stored_10442, __active_10263_alt_10402, __active_10263_in_dense_10405, __active_10265_alt_10450, _G_H_10234, _G_L_10231, _active_10263, _active_10265, _bucket_10246, _changed_10277, _delta_10226, _hi_10249, _lo_10248, _start_10227, D, __active_10263_nnz_count_10357, ) = kernel_47c285be9fd44c379f812376af60d975(_start_10227, _bucket_10246, _delta_10226, D, ___D_reached_10250_new_10276_alt_10418, __D_bucket_10228_prev_10264, __D_reached_10250_new_10276, __G_L_10231_stored_10429, __G_L_10231_stored_10442, __active_10263_alt_10402, __active_10265_alt_10450, _G_H_10234, _G_L_10231, _active_10265, _lo_10248, _hi_10249, _active_10263, __D_bucket_10228_prev_10262, _changed_10277, __active_10263_in_dense_10405, ___D_reached_10250_new_10276_in_dense_10421, __active_10263_nnz_count_10357, __lo_10248_local_14452, __hi_10249_local_14455, ___active_10263_nnz_count_10357_local_14458, finch_size(D, 0), finch_size(D, 1))
                    ___active_10263_nnz_count_10357_local_14458 = glam_release!(___active_10263_nnz_count_10357_local_14458, glam_args)
                    __active_10265_in_dense_10453 = glam_release!(__active_10265_in_dense_10453, glam_args)
                    __hi_10249_local_14455 = glam_release!(__hi_10249_local_14455, glam_args)
                    __lo_10248_local_14452 = glam_release!(__lo_10248_local_14452, glam_args)
                    while _changed_10277[]
                        _changed_10277 = glam_release!(_changed_10277, glam_args)
                        ___D_reached_10250_new_10276_in_dense_10421 = glam_release!(___D_reached_10250_new_10276_in_dense_10421, glam_args)
                        if __active_10263_in_dense_10405[]
                            __active_10263_in_dense_10405 = glam_release!(__active_10263_in_dense_10405, glam_args)
                            ___D_reached_10250_new_10276_size_10424 = glam_size(__D_reached_10250_new_10276, 0)
                            ___D_reached_10250_new_10276_size_10425 = glam_size(__D_reached_10250_new_10276, 1)
                            __active_10263_stored_10426 = glam_nnz(_active_10263, __active_10263_nnz_count_10357, 0)
                            __active_10263_stored_10427 = glam_nnz(_active_10263, __active_10263_nnz_count_10357, 1)
                            __G_L_10231_size_10428 = glam_size(_G_L_10231, 0)
                            ___D_reached_10250_new_10276_est_10430 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                            ___D_reached_10250_new_10276_use_dense_10423 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (___D_reached_10250_new_10276_alt_10418, ___D_reached_10250_new_10276_use_dense_10423, __D_bucket_10228_prev_10262, __D_bucket_10228_prev_10264, __D_reached_10250_new_10276, __G_L_10231_stored_10429, __G_L_10231_stored_10442, __active_10263_alt_10402, __active_10265_alt_10450, _G_H_10234, _G_L_10231, _active_10263, _active_10265, _bucket_10246, _delta_10226, _hi_10249, _lo_10248, _start_10227, D, ) = kernel_f56b61e7587144489d12f920384fccf3(__active_10263_stored_10426, __active_10263_stored_10427, __G_L_10231_size_10428, __G_L_10231_stored_10429, ___D_reached_10250_new_10276_size_10424, ___D_reached_10250_new_10276_size_10425, ___D_reached_10250_new_10276_alt_10418, __D_bucket_10228_prev_10262, __D_bucket_10228_prev_10264, __D_reached_10250_new_10276, __G_L_10231_stored_10442, __active_10263_alt_10402, __active_10265_alt_10450, _G_H_10234, _G_L_10231, _active_10263, _active_10265, _bucket_10246, _delta_10226, _hi_10249, _lo_10248, _start_10227, D, ___D_reached_10250_new_10276_est_10430, ___D_reached_10250_new_10276_use_dense_10423)
                            ___D_reached_10250_new_10276_est_10430 = glam_release!(___D_reached_10250_new_10276_est_10430, glam_args)
                            ___D_reached_10250_new_10276_size_10424 = glam_release!(___D_reached_10250_new_10276_size_10424, glam_args)
                            ___D_reached_10250_new_10276_size_10425 = glam_release!(___D_reached_10250_new_10276_size_10425, glam_args)
                            __G_L_10231_size_10428 = glam_release!(__G_L_10231_size_10428, glam_args)
                            __active_10263_stored_10426 = glam_release!(__active_10263_stored_10426, glam_args)
                            __active_10263_stored_10427 = glam_release!(__active_10263_stored_10427, glam_args)
                            if ___D_reached_10250_new_10276_use_dense_10423[]
                                ___D_reached_10250_new_10276_nnz_count_10422 = glam_release!(___D_reached_10250_new_10276_nnz_count_10422, glam_args)
                                __D_reached_10250_new_10276 = glam_release!(__D_reached_10250_new_10276, glam_args)
                                __D_reached_10250_new_10276 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_active_10263, 0), finch_size(_G_L_10231, 1), ))
                                ___D_reached_10250_new_10276_nnz_count_10422 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                                ____D_reached_10250_new_10276_nnz_count_10422_local_14662 = Finch.Scalar{0, Int64}(0)
                                (___D_reached_10250_new_10276_alt_10418, __D_bucket_10228_prev_10262, __D_bucket_10228_prev_10264, __D_reached_10250_new_10276, __G_L_10231_stored_10429, __G_L_10231_stored_10442, __active_10263_alt_10402, __active_10265_alt_10450, _G_H_10234, _G_L_10231, _active_10263, _active_10265, _bucket_10246, _delta_10226, _hi_10249, _lo_10248, _start_10227, D, ___D_reached_10250_new_10276_nnz_count_10422, ) = kernel_530bff9d00a54942b1bee84fc1b9dcfb(_active_10263, _G_L_10231, ___D_reached_10250_new_10276_alt_10418, __D_bucket_10228_prev_10262, __D_bucket_10228_prev_10264, __G_L_10231_stored_10429, __G_L_10231_stored_10442, __active_10263_alt_10402, __active_10265_alt_10450, _G_H_10234, _active_10265, _bucket_10246, _delta_10226, _hi_10249, _lo_10248, _start_10227, D, __D_reached_10250_new_10276, ___D_reached_10250_new_10276_nnz_count_10422, ____D_reached_10250_new_10276_nnz_count_10422_local_14662, finch_size(_active_10263, 0), finch_size(_active_10263, 1), finch_size(_G_L_10231, 1))
                                ____D_reached_10250_new_10276_nnz_count_10422_local_14662 = glam_release!(____D_reached_10250_new_10276_nnz_count_10422_local_14662, glam_args)
                                ___D_reached_10250_new_10276_use_dense_10423 = glam_release!(___D_reached_10250_new_10276_use_dense_10423, glam_args)
                                ___D_reached_10250_new_10276_stored_10431 = glam_nnz(__D_reached_10250_new_10276, ___D_reached_10250_new_10276_nnz_count_10422, 0)
                                ___D_reached_10250_new_10276_stored_10432 = glam_nnz(__D_reached_10250_new_10276, ___D_reached_10250_new_10276_nnz_count_10422, 1)
                                ___D_reached_10250_new_10276_size_10433 = glam_size(__D_reached_10250_new_10276, 0)
                                ___D_reached_10250_new_10276_size_10434 = glam_size(__D_reached_10250_new_10276, 1)
                                ___D_reached_10250_new_10276_use_dense_10423 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                ___D_reached_10250_new_10276_to_sparse_10435 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (___D_reached_10250_new_10276_alt_10418, ___D_reached_10250_new_10276_to_sparse_10435, ___D_reached_10250_new_10276_use_dense_10423, __D_bucket_10228_prev_10262, __D_bucket_10228_prev_10264, __D_reached_10250_new_10276, __G_L_10231_stored_10429, __G_L_10231_stored_10442, __active_10263_alt_10402, __active_10265_alt_10450, _G_H_10234, _G_L_10231, _active_10263, _active_10265, _bucket_10246, _delta_10226, _hi_10249, _lo_10248, _start_10227, D, ) = kernel_a1d325ddbe7943b58e6d0024f785e755(___D_reached_10250_new_10276_stored_10431, ___D_reached_10250_new_10276_stored_10432, ___D_reached_10250_new_10276_size_10433, ___D_reached_10250_new_10276_size_10434, ___D_reached_10250_new_10276_alt_10418, __D_bucket_10228_prev_10262, __D_bucket_10228_prev_10264, __D_reached_10250_new_10276, __G_L_10231_stored_10429, __G_L_10231_stored_10442, __active_10263_alt_10402, __active_10265_alt_10450, _G_H_10234, _G_L_10231, _active_10263, _active_10265, _bucket_10246, _delta_10226, _hi_10249, _lo_10248, _start_10227, D, ___D_reached_10250_new_10276_use_dense_10423, ___D_reached_10250_new_10276_to_sparse_10435)
                                ___D_reached_10250_new_10276_size_10433 = glam_release!(___D_reached_10250_new_10276_size_10433, glam_args)
                                ___D_reached_10250_new_10276_size_10434 = glam_release!(___D_reached_10250_new_10276_size_10434, glam_args)
                                ___D_reached_10250_new_10276_stored_10431 = glam_release!(___D_reached_10250_new_10276_stored_10431, glam_args)
                                ___D_reached_10250_new_10276_stored_10432 = glam_release!(___D_reached_10250_new_10276_stored_10432, glam_args)
                                if ___D_reached_10250_new_10276_to_sparse_10435[]
                                    ___D_reached_10250_new_10276_to_sparse_10435 = glam_release!(___D_reached_10250_new_10276_to_sparse_10435, glam_args)
                                    ___D_reached_10250_new_10276_alt_10418 = glam_release!(___D_reached_10250_new_10276_alt_10418, glam_args)
                                    ___D_reached_10250_new_10276_alt_10418 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_reached_10250_new_10276, 0), finch_size(__D_reached_10250_new_10276, 1), ))
                                    (___D_reached_10250_new_10276_alt_10418, ___D_reached_10250_new_10276_use_dense_10423, __D_bucket_10228_prev_10262, __D_bucket_10228_prev_10264, __D_reached_10250_new_10276, __G_L_10231_stored_10429, __G_L_10231_stored_10442, __active_10263_alt_10402, __active_10265_alt_10450, _G_H_10234, _G_L_10231, _active_10263, _active_10265, _bucket_10246, _delta_10226, _hi_10249, _lo_10248, _start_10227, D, ) = kernel_66ce5ad0585e460ea00a1aa7290b40da(__D_reached_10250_new_10276, ___D_reached_10250_new_10276_use_dense_10423, __D_bucket_10228_prev_10262, __D_bucket_10228_prev_10264, __G_L_10231_stored_10429, __G_L_10231_stored_10442, __active_10263_alt_10402, __active_10265_alt_10450, _G_H_10234, _G_L_10231, _active_10263, _active_10265, _bucket_10246, _delta_10226, _hi_10249, _lo_10248, _start_10227, D, ___D_reached_10250_new_10276_alt_10418, finch_size(__D_reached_10250_new_10276, 0), finch_size(__D_reached_10250_new_10276, 1))
                                else
                                    ___D_reached_10250_new_10276_to_sparse_10435 = glam_release!(___D_reached_10250_new_10276_to_sparse_10435, glam_args)
                                end
                            else
                                ___D_reached_10250_new_10276_alt_10418 = glam_release!(___D_reached_10250_new_10276_alt_10418, glam_args)
                                ___D_reached_10250_new_10276_alt_10418 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_10263, 0), finch_size(_G_L_10231, 1), ))
                                (___D_reached_10250_new_10276_alt_10418, ___D_reached_10250_new_10276_use_dense_10423, __D_bucket_10228_prev_10262, __D_bucket_10228_prev_10264, __D_reached_10250_new_10276, __G_L_10231_stored_10429, __G_L_10231_stored_10442, __active_10263_alt_10402, __active_10265_alt_10450, _G_H_10234, _G_L_10231, _active_10263, _active_10265, _bucket_10246, _delta_10226, _hi_10249, _lo_10248, _start_10227, D, ) = kernel_06a29afc30bf43d28e7d9999b1c7d269(_active_10263, _G_L_10231, ___D_reached_10250_new_10276_use_dense_10423, __D_bucket_10228_prev_10262, __D_bucket_10228_prev_10264, __D_reached_10250_new_10276, __G_L_10231_stored_10429, __G_L_10231_stored_10442, __active_10263_alt_10402, __active_10265_alt_10450, _G_H_10234, _active_10265, _bucket_10246, _delta_10226, _hi_10249, _lo_10248, _start_10227, D, ___D_reached_10250_new_10276_alt_10418, finch_size(_active_10263, 0), finch_size(_active_10263, 1), finch_size(_G_L_10231, 1))
                            end
                            ___D_reached_10250_new_10276_in_dense_10421 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (___D_reached_10250_new_10276_alt_10418, ___D_reached_10250_new_10276_in_dense_10421, __D_bucket_10228_prev_10262, __D_bucket_10228_prev_10264, __D_reached_10250_new_10276, __G_L_10231_stored_10429, __G_L_10231_stored_10442, __active_10263_alt_10402, __active_10265_alt_10450, _G_H_10234, _G_L_10231, _active_10263, _active_10265, _bucket_10246, _delta_10226, _hi_10249, _lo_10248, _start_10227, D, ) = kernel_0929963a04aa4525b3d90336b5e3930d(___D_reached_10250_new_10276_use_dense_10423, ___D_reached_10250_new_10276_alt_10418, __D_bucket_10228_prev_10262, __D_bucket_10228_prev_10264, __D_reached_10250_new_10276, __G_L_10231_stored_10429, __G_L_10231_stored_10442, __active_10263_alt_10402, __active_10265_alt_10450, _G_H_10234, _G_L_10231, _active_10263, _active_10265, _bucket_10246, _delta_10226, _hi_10249, _lo_10248, _start_10227, D, ___D_reached_10250_new_10276_in_dense_10421)
                            ___D_reached_10250_new_10276_use_dense_10423 = glam_release!(___D_reached_10250_new_10276_use_dense_10423, glam_args)
                        else
                            __active_10263_in_dense_10405 = glam_release!(__active_10263_in_dense_10405, glam_args)
                            ___D_reached_10250_new_10276_size_10437 = glam_size(__D_reached_10250_new_10276, 0)
                            ___D_reached_10250_new_10276_size_10438 = glam_size(__D_reached_10250_new_10276, 1)
                            ___active_10263_alt_10402_size_10439 = glam_size(__active_10263_alt_10402, 0)
                            ___active_10263_alt_10402_stored_10440 = glam_dimension_size(__active_10263_alt_10402, 1)
                            __G_L_10231_size_10441 = glam_size(_G_L_10231, 0)
                            ___D_reached_10250_new_10276_est_10443 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                            ___D_reached_10250_new_10276_use_dense_10436 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (___D_reached_10250_new_10276_alt_10418, ___D_reached_10250_new_10276_use_dense_10436, __D_bucket_10228_prev_10262, __D_bucket_10228_prev_10264, __D_reached_10250_new_10276, __G_L_10231_stored_10429, __G_L_10231_stored_10442, __active_10263_alt_10402, __active_10265_alt_10450, _G_H_10234, _G_L_10231, _active_10263, _active_10265, _bucket_10246, _delta_10226, _hi_10249, _lo_10248, _start_10227, D, ) = kernel_3c24c2e689c741ed85fe1cf73dc669a9(___active_10263_alt_10402_size_10439, ___active_10263_alt_10402_stored_10440, __G_L_10231_size_10441, __G_L_10231_stored_10442, ___D_reached_10250_new_10276_size_10437, ___D_reached_10250_new_10276_size_10438, ___D_reached_10250_new_10276_alt_10418, __D_bucket_10228_prev_10262, __D_bucket_10228_prev_10264, __D_reached_10250_new_10276, __G_L_10231_stored_10429, __active_10263_alt_10402, __active_10265_alt_10450, _G_H_10234, _G_L_10231, _active_10263, _active_10265, _bucket_10246, _delta_10226, _hi_10249, _lo_10248, _start_10227, D, ___D_reached_10250_new_10276_est_10443, ___D_reached_10250_new_10276_use_dense_10436)
                            ___D_reached_10250_new_10276_est_10443 = glam_release!(___D_reached_10250_new_10276_est_10443, glam_args)
                            ___D_reached_10250_new_10276_size_10437 = glam_release!(___D_reached_10250_new_10276_size_10437, glam_args)
                            ___D_reached_10250_new_10276_size_10438 = glam_release!(___D_reached_10250_new_10276_size_10438, glam_args)
                            ___active_10263_alt_10402_size_10439 = glam_release!(___active_10263_alt_10402_size_10439, glam_args)
                            ___active_10263_alt_10402_stored_10440 = glam_release!(___active_10263_alt_10402_stored_10440, glam_args)
                            __G_L_10231_size_10441 = glam_release!(__G_L_10231_size_10441, glam_args)
                            if ___D_reached_10250_new_10276_use_dense_10436[]
                                ___D_reached_10250_new_10276_nnz_count_10422 = glam_release!(___D_reached_10250_new_10276_nnz_count_10422, glam_args)
                                __D_reached_10250_new_10276 = glam_release!(__D_reached_10250_new_10276, glam_args)
                                __D_reached_10250_new_10276 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_10263_alt_10402, 0), finch_size(_G_L_10231, 1), ))
                                ___D_reached_10250_new_10276_nnz_count_10422 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                                ____D_reached_10250_new_10276_nnz_count_10422_local_15059 = Finch.Scalar{0, Int64}(0)
                                (___D_reached_10250_new_10276_alt_10418, __D_bucket_10228_prev_10262, __D_bucket_10228_prev_10264, __D_reached_10250_new_10276, __G_L_10231_stored_10429, __G_L_10231_stored_10442, __active_10263_alt_10402, __active_10265_alt_10450, _G_H_10234, _G_L_10231, _active_10263, _active_10265, _bucket_10246, _delta_10226, _hi_10249, _lo_10248, _start_10227, D, ___D_reached_10250_new_10276_nnz_count_10422, ) = kernel_b5a03357dc9646f29563d45f3c71bf25(__active_10263_alt_10402, _G_L_10231, ___D_reached_10250_new_10276_alt_10418, __D_bucket_10228_prev_10262, __D_bucket_10228_prev_10264, __G_L_10231_stored_10429, __G_L_10231_stored_10442, __active_10265_alt_10450, _G_H_10234, _active_10263, _active_10265, _bucket_10246, _delta_10226, _hi_10249, _lo_10248, _start_10227, D, __D_reached_10250_new_10276, ___D_reached_10250_new_10276_nnz_count_10422, ____D_reached_10250_new_10276_nnz_count_10422_local_15059, finch_size(__active_10263_alt_10402, 0), finch_size(__active_10263_alt_10402, 1), finch_size(_G_L_10231, 1))
                                ____D_reached_10250_new_10276_nnz_count_10422_local_15059 = glam_release!(____D_reached_10250_new_10276_nnz_count_10422_local_15059, glam_args)
                                ___D_reached_10250_new_10276_use_dense_10436 = glam_release!(___D_reached_10250_new_10276_use_dense_10436, glam_args)
                                ___D_reached_10250_new_10276_stored_10444 = glam_nnz(__D_reached_10250_new_10276, ___D_reached_10250_new_10276_nnz_count_10422, 0)
                                ___D_reached_10250_new_10276_stored_10445 = glam_nnz(__D_reached_10250_new_10276, ___D_reached_10250_new_10276_nnz_count_10422, 1)
                                ___D_reached_10250_new_10276_size_10446 = glam_size(__D_reached_10250_new_10276, 0)
                                ___D_reached_10250_new_10276_size_10447 = glam_size(__D_reached_10250_new_10276, 1)
                                ___D_reached_10250_new_10276_use_dense_10436 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                ___D_reached_10250_new_10276_to_sparse_10448 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (___D_reached_10250_new_10276_alt_10418, ___D_reached_10250_new_10276_to_sparse_10448, ___D_reached_10250_new_10276_use_dense_10436, __D_bucket_10228_prev_10262, __D_bucket_10228_prev_10264, __D_reached_10250_new_10276, __G_L_10231_stored_10429, __G_L_10231_stored_10442, __active_10263_alt_10402, __active_10265_alt_10450, _G_H_10234, _G_L_10231, _active_10263, _active_10265, _bucket_10246, _delta_10226, _hi_10249, _lo_10248, _start_10227, D, ) = kernel_a1d325ddbe7943b58e6d0024f785e755(___D_reached_10250_new_10276_stored_10444, ___D_reached_10250_new_10276_stored_10445, ___D_reached_10250_new_10276_size_10446, ___D_reached_10250_new_10276_size_10447, ___D_reached_10250_new_10276_alt_10418, __D_bucket_10228_prev_10262, __D_bucket_10228_prev_10264, __D_reached_10250_new_10276, __G_L_10231_stored_10429, __G_L_10231_stored_10442, __active_10263_alt_10402, __active_10265_alt_10450, _G_H_10234, _G_L_10231, _active_10263, _active_10265, _bucket_10246, _delta_10226, _hi_10249, _lo_10248, _start_10227, D, ___D_reached_10250_new_10276_use_dense_10436, ___D_reached_10250_new_10276_to_sparse_10448)
                                ___D_reached_10250_new_10276_size_10446 = glam_release!(___D_reached_10250_new_10276_size_10446, glam_args)
                                ___D_reached_10250_new_10276_size_10447 = glam_release!(___D_reached_10250_new_10276_size_10447, glam_args)
                                ___D_reached_10250_new_10276_stored_10444 = glam_release!(___D_reached_10250_new_10276_stored_10444, glam_args)
                                ___D_reached_10250_new_10276_stored_10445 = glam_release!(___D_reached_10250_new_10276_stored_10445, glam_args)
                                if ___D_reached_10250_new_10276_to_sparse_10448[]
                                    ___D_reached_10250_new_10276_to_sparse_10448 = glam_release!(___D_reached_10250_new_10276_to_sparse_10448, glam_args)
                                    ___D_reached_10250_new_10276_alt_10418 = glam_release!(___D_reached_10250_new_10276_alt_10418, glam_args)
                                    ___D_reached_10250_new_10276_alt_10418 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_reached_10250_new_10276, 0), finch_size(__D_reached_10250_new_10276, 1), ))
                                    (___D_reached_10250_new_10276_alt_10418, ___D_reached_10250_new_10276_use_dense_10436, __D_bucket_10228_prev_10262, __D_bucket_10228_prev_10264, __D_reached_10250_new_10276, __G_L_10231_stored_10429, __G_L_10231_stored_10442, __active_10263_alt_10402, __active_10265_alt_10450, _G_H_10234, _G_L_10231, _active_10263, _active_10265, _bucket_10246, _delta_10226, _hi_10249, _lo_10248, _start_10227, D, ) = kernel_66ce5ad0585e460ea00a1aa7290b40da(__D_reached_10250_new_10276, ___D_reached_10250_new_10276_use_dense_10436, __D_bucket_10228_prev_10262, __D_bucket_10228_prev_10264, __G_L_10231_stored_10429, __G_L_10231_stored_10442, __active_10263_alt_10402, __active_10265_alt_10450, _G_H_10234, _G_L_10231, _active_10263, _active_10265, _bucket_10246, _delta_10226, _hi_10249, _lo_10248, _start_10227, D, ___D_reached_10250_new_10276_alt_10418, finch_size(__D_reached_10250_new_10276, 0), finch_size(__D_reached_10250_new_10276, 1))
                                else
                                    ___D_reached_10250_new_10276_to_sparse_10448 = glam_release!(___D_reached_10250_new_10276_to_sparse_10448, glam_args)
                                end
                            else
                                ___D_reached_10250_new_10276_alt_10418 = glam_release!(___D_reached_10250_new_10276_alt_10418, glam_args)
                                ___D_reached_10250_new_10276_alt_10418 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__active_10263_alt_10402, 0), finch_size(_G_L_10231, 1), ))
                                (___D_reached_10250_new_10276_alt_10418, ___D_reached_10250_new_10276_use_dense_10436, __D_bucket_10228_prev_10262, __D_bucket_10228_prev_10264, __D_reached_10250_new_10276, __G_L_10231_stored_10429, __G_L_10231_stored_10442, __active_10263_alt_10402, __active_10265_alt_10450, _G_H_10234, _G_L_10231, _active_10263, _active_10265, _bucket_10246, _delta_10226, _hi_10249, _lo_10248, _start_10227, D, ) = kernel_ed441cf3ac294b60a16122f79268b1b6(__active_10263_alt_10402, _G_L_10231, ___D_reached_10250_new_10276_use_dense_10436, __D_bucket_10228_prev_10262, __D_bucket_10228_prev_10264, __D_reached_10250_new_10276, __G_L_10231_stored_10429, __G_L_10231_stored_10442, __active_10265_alt_10450, _G_H_10234, _active_10263, _active_10265, _bucket_10246, _delta_10226, _hi_10249, _lo_10248, _start_10227, D, ___D_reached_10250_new_10276_alt_10418, finch_size(__active_10263_alt_10402, 0), finch_size(__active_10263_alt_10402, 1), finch_size(_G_L_10231, 1))
                            end
                            ___D_reached_10250_new_10276_in_dense_10421 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (___D_reached_10250_new_10276_alt_10418, ___D_reached_10250_new_10276_in_dense_10421, __D_bucket_10228_prev_10262, __D_bucket_10228_prev_10264, __D_reached_10250_new_10276, __G_L_10231_stored_10429, __G_L_10231_stored_10442, __active_10263_alt_10402, __active_10265_alt_10450, _G_H_10234, _G_L_10231, _active_10263, _active_10265, _bucket_10246, _delta_10226, _hi_10249, _lo_10248, _start_10227, D, ) = kernel_0929963a04aa4525b3d90336b5e3930d(___D_reached_10250_new_10276_use_dense_10436, ___D_reached_10250_new_10276_alt_10418, __D_bucket_10228_prev_10262, __D_bucket_10228_prev_10264, __D_reached_10250_new_10276, __G_L_10231_stored_10429, __G_L_10231_stored_10442, __active_10263_alt_10402, __active_10265_alt_10450, _G_H_10234, _G_L_10231, _active_10263, _active_10265, _bucket_10246, _delta_10226, _hi_10249, _lo_10248, _start_10227, D, ___D_reached_10250_new_10276_in_dense_10421)
                            ___D_reached_10250_new_10276_use_dense_10436 = glam_release!(___D_reached_10250_new_10276_use_dense_10436, glam_args)
                        end
                        if ___D_reached_10250_new_10276_in_dense_10421[]
                            (___D_reached_10250_new_10276_alt_10418, ___D_reached_10250_new_10276_in_dense_10421, __D_bucket_10228_prev_10262, __D_bucket_10228_prev_10264, __D_reached_10250_new_10276, __G_L_10231_stored_10429, __G_L_10231_stored_10442, __active_10263_alt_10402, __active_10265_alt_10450, _G_H_10234, _G_L_10231, _active_10263, _active_10265, _bucket_10246, _delta_10226, _hi_10249, _lo_10248, _start_10227, D, ) = kernel_50f38320234c4e0991267a1e7696131a(D, __D_reached_10250_new_10276, ___D_reached_10250_new_10276_alt_10418, ___D_reached_10250_new_10276_in_dense_10421, __D_bucket_10228_prev_10262, __D_bucket_10228_prev_10264, __G_L_10231_stored_10429, __G_L_10231_stored_10442, __active_10263_alt_10402, __active_10265_alt_10450, _G_H_10234, _G_L_10231, _active_10263, _active_10265, _bucket_10246, _delta_10226, _hi_10249, _lo_10248, _start_10227, finch_size(D, 0), finch_size(D, 1))
                            __active_10263_size_10407 = glam_size(_active_10263, 0)
                            __active_10263_size_10408 = glam_size(_active_10263, 1)
                            ___D_reached_10250_new_10276_stored_10409 = glam_nnz(__D_reached_10250_new_10276, ___D_reached_10250_new_10276_nnz_count_10422, 0)
                            ___D_reached_10250_new_10276_stored_10410 = glam_nnz(__D_reached_10250_new_10276, ___D_reached_10250_new_10276_nnz_count_10422, 1)
                            __active_10263_est_10411 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                            __active_10263_use_dense_10406 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (___D_reached_10250_new_10276_alt_10418, ___D_reached_10250_new_10276_in_dense_10421, __D_bucket_10228_prev_10262, __D_bucket_10228_prev_10264, __D_reached_10250_new_10276, __G_L_10231_stored_10429, __G_L_10231_stored_10442, __active_10263_alt_10402, __active_10263_use_dense_10406, __active_10265_alt_10450, _G_H_10234, _G_L_10231, _active_10263, _active_10265, _bucket_10246, _delta_10226, _hi_10249, _lo_10248, _start_10227, D, ) = kernel_4e42349c0fc74f838178f63421bbbad6(___D_reached_10250_new_10276_stored_10409, ___D_reached_10250_new_10276_stored_10410, __active_10263_size_10407, __active_10263_size_10408, ___D_reached_10250_new_10276_alt_10418, ___D_reached_10250_new_10276_in_dense_10421, __D_bucket_10228_prev_10262, __D_bucket_10228_prev_10264, __D_reached_10250_new_10276, __G_L_10231_stored_10429, __G_L_10231_stored_10442, __active_10263_alt_10402, __active_10265_alt_10450, _G_H_10234, _G_L_10231, _active_10263, _active_10265, _bucket_10246, _delta_10226, _hi_10249, _lo_10248, _start_10227, D, __active_10263_est_10411, __active_10263_use_dense_10406)
                            ___D_reached_10250_new_10276_stored_10409 = glam_release!(___D_reached_10250_new_10276_stored_10409, glam_args)
                            ___D_reached_10250_new_10276_stored_10410 = glam_release!(___D_reached_10250_new_10276_stored_10410, glam_args)
                            __active_10263_est_10411 = glam_release!(__active_10263_est_10411, glam_args)
                            __active_10263_size_10407 = glam_release!(__active_10263_size_10407, glam_args)
                            __active_10263_size_10408 = glam_release!(__active_10263_size_10408, glam_args)
                            if __active_10263_use_dense_10406[]
                                __active_10263_nnz_count_10357 = glam_release!(__active_10263_nnz_count_10357, glam_args)
                                _active_10263 = glam_release!(_active_10263, glam_args)
                                _active_10263 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__D_reached_10250_new_10276, 0), finch_size(__D_reached_10250_new_10276, 1), ))
                                __active_10263_nnz_count_10357 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                                __lo_10248_local_15643 = Finch.Scalar{0.0, Float64}(0.0)
                                __hi_10249_local_15646 = Finch.Scalar{0.0, Float64}(0.0)
                                ___active_10263_nnz_count_10357_local_15649 = Finch.Scalar{0, Int64}(0)
                                (___D_reached_10250_new_10276_alt_10418, ___D_reached_10250_new_10276_in_dense_10421, __D_bucket_10228_prev_10262, __D_bucket_10228_prev_10264, __D_reached_10250_new_10276, __G_L_10231_stored_10429, __G_L_10231_stored_10442, __active_10263_alt_10402, __active_10265_alt_10450, _G_H_10234, _G_L_10231, _active_10263, _active_10265, _bucket_10246, _delta_10226, _hi_10249, _lo_10248, _start_10227, D, __active_10263_nnz_count_10357, ) = kernel_e87047bc3caf40a78909363a862f2238(__D_reached_10250_new_10276, __D_bucket_10228_prev_10262, D, _lo_10248, _hi_10249, ___D_reached_10250_new_10276_alt_10418, ___D_reached_10250_new_10276_in_dense_10421, __D_bucket_10228_prev_10264, __G_L_10231_stored_10429, __G_L_10231_stored_10442, __active_10263_alt_10402, __active_10265_alt_10450, _G_H_10234, _G_L_10231, _active_10265, _bucket_10246, _delta_10226, _start_10227, _active_10263, __active_10263_nnz_count_10357, __lo_10248_local_15643, __hi_10249_local_15646, ___active_10263_nnz_count_10357_local_15649, finch_size(__D_reached_10250_new_10276, 0), finch_size(__D_reached_10250_new_10276, 1))
                                ___active_10263_nnz_count_10357_local_15649 = glam_release!(___active_10263_nnz_count_10357_local_15649, glam_args)
                                __active_10263_use_dense_10406 = glam_release!(__active_10263_use_dense_10406, glam_args)
                                __hi_10249_local_15646 = glam_release!(__hi_10249_local_15646, glam_args)
                                __lo_10248_local_15643 = glam_release!(__lo_10248_local_15643, glam_args)
                                __active_10263_stored_10412 = glam_nnz(_active_10263, __active_10263_nnz_count_10357, 0)
                                __active_10263_stored_10413 = glam_nnz(_active_10263, __active_10263_nnz_count_10357, 1)
                                __active_10263_size_10414 = glam_size(_active_10263, 0)
                                __active_10263_size_10415 = glam_size(_active_10263, 1)
                                __active_10263_use_dense_10406 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                __active_10263_to_sparse_10416 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (___D_reached_10250_new_10276_alt_10418, ___D_reached_10250_new_10276_in_dense_10421, __D_bucket_10228_prev_10262, __D_bucket_10228_prev_10264, __D_reached_10250_new_10276, __G_L_10231_stored_10429, __G_L_10231_stored_10442, __active_10263_alt_10402, __active_10263_to_sparse_10416, __active_10263_use_dense_10406, __active_10265_alt_10450, _G_H_10234, _G_L_10231, _active_10263, _active_10265, _bucket_10246, _delta_10226, _hi_10249, _lo_10248, _start_10227, D, ) = kernel_1a2064f80ea34e62a064028a183f3f46(__active_10263_stored_10412, __active_10263_stored_10413, __active_10263_size_10414, __active_10263_size_10415, ___D_reached_10250_new_10276_alt_10418, ___D_reached_10250_new_10276_in_dense_10421, __D_bucket_10228_prev_10262, __D_bucket_10228_prev_10264, __D_reached_10250_new_10276, __G_L_10231_stored_10429, __G_L_10231_stored_10442, __active_10263_alt_10402, __active_10265_alt_10450, _G_H_10234, _G_L_10231, _active_10263, _active_10265, _bucket_10246, _delta_10226, _hi_10249, _lo_10248, _start_10227, D, __active_10263_use_dense_10406, __active_10263_to_sparse_10416)
                                __active_10263_size_10414 = glam_release!(__active_10263_size_10414, glam_args)
                                __active_10263_size_10415 = glam_release!(__active_10263_size_10415, glam_args)
                                __active_10263_stored_10412 = glam_release!(__active_10263_stored_10412, glam_args)
                                __active_10263_stored_10413 = glam_release!(__active_10263_stored_10413, glam_args)
                                if __active_10263_to_sparse_10416[]
                                    __active_10263_to_sparse_10416 = glam_release!(__active_10263_to_sparse_10416, glam_args)
                                    __active_10263_alt_10402 = glam_release!(__active_10263_alt_10402, glam_args)
                                    __active_10263_alt_10402 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_10263, 0), finch_size(_active_10263, 1), ))
                                    (___D_reached_10250_new_10276_alt_10418, ___D_reached_10250_new_10276_in_dense_10421, __D_bucket_10228_prev_10262, __D_bucket_10228_prev_10264, __D_reached_10250_new_10276, __G_L_10231_stored_10429, __G_L_10231_stored_10442, __active_10263_alt_10402, __active_10263_use_dense_10406, __active_10265_alt_10450, _G_H_10234, _G_L_10231, _active_10263, _active_10265, _bucket_10246, _delta_10226, _hi_10249, _lo_10248, _start_10227, D, ) = kernel_1fac178248154d6ab2c32b637f3fe57d(_active_10263, ___D_reached_10250_new_10276_alt_10418, ___D_reached_10250_new_10276_in_dense_10421, __D_bucket_10228_prev_10262, __D_bucket_10228_prev_10264, __D_reached_10250_new_10276, __G_L_10231_stored_10429, __G_L_10231_stored_10442, __active_10263_use_dense_10406, __active_10265_alt_10450, _G_H_10234, _G_L_10231, _active_10265, _bucket_10246, _delta_10226, _hi_10249, _lo_10248, _start_10227, D, __active_10263_alt_10402, finch_size(_active_10263, 0), finch_size(_active_10263, 1))
                                else
                                    __active_10263_to_sparse_10416 = glam_release!(__active_10263_to_sparse_10416, glam_args)
                                end
                            else
                                __active_10263_alt_10402 = glam_release!(__active_10263_alt_10402, glam_args)
                                __active_10263_alt_10402 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_reached_10250_new_10276, 0), finch_size(__D_reached_10250_new_10276, 1), ))
                                __lo_10248_local_15716 = Finch.Scalar{0.0, Float64}(0.0)
                                __hi_10249_local_15719 = Finch.Scalar{0.0, Float64}(0.0)
                                (___D_reached_10250_new_10276_alt_10418, ___D_reached_10250_new_10276_in_dense_10421, __D_bucket_10228_prev_10262, __D_bucket_10228_prev_10264, __D_reached_10250_new_10276, __G_L_10231_stored_10429, __G_L_10231_stored_10442, __active_10263_alt_10402, __active_10263_use_dense_10406, __active_10265_alt_10450, _G_H_10234, _G_L_10231, _active_10263, _active_10265, _bucket_10246, _delta_10226, _hi_10249, _lo_10248, _start_10227, D, ) = kernel_31e5646cfaaa41b79a29ebba6fb19595(__D_reached_10250_new_10276, __D_bucket_10228_prev_10262, D, _lo_10248, _hi_10249, ___D_reached_10250_new_10276_alt_10418, ___D_reached_10250_new_10276_in_dense_10421, __D_bucket_10228_prev_10264, __G_L_10231_stored_10429, __G_L_10231_stored_10442, __active_10263_use_dense_10406, __active_10265_alt_10450, _G_H_10234, _G_L_10231, _active_10263, _active_10265, _bucket_10246, _delta_10226, _start_10227, __active_10263_alt_10402, __lo_10248_local_15716, __hi_10249_local_15719, finch_size(__D_reached_10250_new_10276, 0), finch_size(__D_reached_10250_new_10276, 1))
                                __hi_10249_local_15719 = glam_release!(__hi_10249_local_15719, glam_args)
                                __lo_10248_local_15716 = glam_release!(__lo_10248_local_15716, glam_args)
                            end
                        else
                            (___D_reached_10250_new_10276_alt_10418, ___D_reached_10250_new_10276_in_dense_10421, __D_bucket_10228_prev_10262, __D_bucket_10228_prev_10264, __D_reached_10250_new_10276, __G_L_10231_stored_10429, __G_L_10231_stored_10442, __active_10263_alt_10402, __active_10265_alt_10450, _G_H_10234, _G_L_10231, _active_10263, _active_10265, _bucket_10246, _delta_10226, _hi_10249, _lo_10248, _start_10227, D, ) = kernel_2f57a6ef269c402d826203fcf04fe0fe(D, ___D_reached_10250_new_10276_alt_10418, ___D_reached_10250_new_10276_in_dense_10421, __D_bucket_10228_prev_10262, __D_bucket_10228_prev_10264, __D_reached_10250_new_10276, __G_L_10231_stored_10429, __G_L_10231_stored_10442, __active_10263_alt_10402, __active_10265_alt_10450, _G_H_10234, _G_L_10231, _active_10263, _active_10265, _bucket_10246, _delta_10226, _hi_10249, _lo_10248, _start_10227, finch_size(D, 0), finch_size(D, 1))
                            __active_10263_size_10407 = glam_size(_active_10263, 0)
                            __active_10263_size_10408 = glam_size(_active_10263, 1)
                            ___D_reached_10250_new_10276_stored_10409 = glam_dimension_size(___D_reached_10250_new_10276_alt_10418, 0)
                            ___D_reached_10250_new_10276_stored_10410 = glam_dimension_size(___D_reached_10250_new_10276_alt_10418, 1)
                            __active_10263_est_10411 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                            __active_10263_use_dense_10406 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (___D_reached_10250_new_10276_alt_10418, ___D_reached_10250_new_10276_in_dense_10421, __D_bucket_10228_prev_10262, __D_bucket_10228_prev_10264, __D_reached_10250_new_10276, __G_L_10231_stored_10429, __G_L_10231_stored_10442, __active_10263_alt_10402, __active_10263_use_dense_10406, __active_10265_alt_10450, _G_H_10234, _G_L_10231, _active_10263, _active_10265, _bucket_10246, _delta_10226, _hi_10249, _lo_10248, _start_10227, D, ) = kernel_4e42349c0fc74f838178f63421bbbad6(___D_reached_10250_new_10276_stored_10409, ___D_reached_10250_new_10276_stored_10410, __active_10263_size_10407, __active_10263_size_10408, ___D_reached_10250_new_10276_alt_10418, ___D_reached_10250_new_10276_in_dense_10421, __D_bucket_10228_prev_10262, __D_bucket_10228_prev_10264, __D_reached_10250_new_10276, __G_L_10231_stored_10429, __G_L_10231_stored_10442, __active_10263_alt_10402, __active_10265_alt_10450, _G_H_10234, _G_L_10231, _active_10263, _active_10265, _bucket_10246, _delta_10226, _hi_10249, _lo_10248, _start_10227, D, __active_10263_est_10411, __active_10263_use_dense_10406)
                            ___D_reached_10250_new_10276_stored_10409 = glam_release!(___D_reached_10250_new_10276_stored_10409, glam_args)
                            ___D_reached_10250_new_10276_stored_10410 = glam_release!(___D_reached_10250_new_10276_stored_10410, glam_args)
                            __active_10263_est_10411 = glam_release!(__active_10263_est_10411, glam_args)
                            __active_10263_size_10407 = glam_release!(__active_10263_size_10407, glam_args)
                            __active_10263_size_10408 = glam_release!(__active_10263_size_10408, glam_args)
                            if __active_10263_use_dense_10406[]
                                __active_10263_nnz_count_10357 = glam_release!(__active_10263_nnz_count_10357, glam_args)
                                _active_10263 = glam_release!(_active_10263, glam_args)
                                _active_10263 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(___D_reached_10250_new_10276_alt_10418, 0), finch_size(___D_reached_10250_new_10276_alt_10418, 1), ))
                                __active_10263_nnz_count_10357 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                                __lo_10248_local_15994 = Finch.Scalar{0.0, Float64}(0.0)
                                __hi_10249_local_15997 = Finch.Scalar{0.0, Float64}(0.0)
                                ___active_10263_nnz_count_10357_local_16000 = Finch.Scalar{0, Int64}(0)
                                (___D_reached_10250_new_10276_alt_10418, ___D_reached_10250_new_10276_in_dense_10421, __D_bucket_10228_prev_10262, __D_bucket_10228_prev_10264, __D_reached_10250_new_10276, __G_L_10231_stored_10429, __G_L_10231_stored_10442, __active_10263_alt_10402, __active_10265_alt_10450, _G_H_10234, _G_L_10231, _active_10263, _active_10265, _bucket_10246, _delta_10226, _hi_10249, _lo_10248, _start_10227, D, __active_10263_nnz_count_10357, ) = kernel_98ca4b1d70bf4ccb978628df1bda0c1e(___D_reached_10250_new_10276_alt_10418, __D_bucket_10228_prev_10262, D, _lo_10248, _hi_10249, ___D_reached_10250_new_10276_in_dense_10421, __D_bucket_10228_prev_10264, __D_reached_10250_new_10276, __G_L_10231_stored_10429, __G_L_10231_stored_10442, __active_10263_alt_10402, __active_10265_alt_10450, _G_H_10234, _G_L_10231, _active_10265, _bucket_10246, _delta_10226, _start_10227, _active_10263, __active_10263_nnz_count_10357, __lo_10248_local_15994, __hi_10249_local_15997, ___active_10263_nnz_count_10357_local_16000, finch_size(___D_reached_10250_new_10276_alt_10418, 0), finch_size(___D_reached_10250_new_10276_alt_10418, 1))
                                ___active_10263_nnz_count_10357_local_16000 = glam_release!(___active_10263_nnz_count_10357_local_16000, glam_args)
                                __active_10263_use_dense_10406 = glam_release!(__active_10263_use_dense_10406, glam_args)
                                __hi_10249_local_15997 = glam_release!(__hi_10249_local_15997, glam_args)
                                __lo_10248_local_15994 = glam_release!(__lo_10248_local_15994, glam_args)
                                __active_10263_stored_10412 = glam_nnz(_active_10263, __active_10263_nnz_count_10357, 0)
                                __active_10263_stored_10413 = glam_nnz(_active_10263, __active_10263_nnz_count_10357, 1)
                                __active_10263_size_10414 = glam_size(_active_10263, 0)
                                __active_10263_size_10415 = glam_size(_active_10263, 1)
                                __active_10263_use_dense_10406 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                __active_10263_to_sparse_10416 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (___D_reached_10250_new_10276_alt_10418, ___D_reached_10250_new_10276_in_dense_10421, __D_bucket_10228_prev_10262, __D_bucket_10228_prev_10264, __D_reached_10250_new_10276, __G_L_10231_stored_10429, __G_L_10231_stored_10442, __active_10263_alt_10402, __active_10263_to_sparse_10416, __active_10263_use_dense_10406, __active_10265_alt_10450, _G_H_10234, _G_L_10231, _active_10263, _active_10265, _bucket_10246, _delta_10226, _hi_10249, _lo_10248, _start_10227, D, ) = kernel_1a2064f80ea34e62a064028a183f3f46(__active_10263_stored_10412, __active_10263_stored_10413, __active_10263_size_10414, __active_10263_size_10415, ___D_reached_10250_new_10276_alt_10418, ___D_reached_10250_new_10276_in_dense_10421, __D_bucket_10228_prev_10262, __D_bucket_10228_prev_10264, __D_reached_10250_new_10276, __G_L_10231_stored_10429, __G_L_10231_stored_10442, __active_10263_alt_10402, __active_10265_alt_10450, _G_H_10234, _G_L_10231, _active_10263, _active_10265, _bucket_10246, _delta_10226, _hi_10249, _lo_10248, _start_10227, D, __active_10263_use_dense_10406, __active_10263_to_sparse_10416)
                                __active_10263_size_10414 = glam_release!(__active_10263_size_10414, glam_args)
                                __active_10263_size_10415 = glam_release!(__active_10263_size_10415, glam_args)
                                __active_10263_stored_10412 = glam_release!(__active_10263_stored_10412, glam_args)
                                __active_10263_stored_10413 = glam_release!(__active_10263_stored_10413, glam_args)
                                if __active_10263_to_sparse_10416[]
                                    __active_10263_to_sparse_10416 = glam_release!(__active_10263_to_sparse_10416, glam_args)
                                    __active_10263_alt_10402 = glam_release!(__active_10263_alt_10402, glam_args)
                                    __active_10263_alt_10402 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_10263, 0), finch_size(_active_10263, 1), ))
                                    (___D_reached_10250_new_10276_alt_10418, ___D_reached_10250_new_10276_in_dense_10421, __D_bucket_10228_prev_10262, __D_bucket_10228_prev_10264, __D_reached_10250_new_10276, __G_L_10231_stored_10429, __G_L_10231_stored_10442, __active_10263_alt_10402, __active_10263_use_dense_10406, __active_10265_alt_10450, _G_H_10234, _G_L_10231, _active_10263, _active_10265, _bucket_10246, _delta_10226, _hi_10249, _lo_10248, _start_10227, D, ) = kernel_1fac178248154d6ab2c32b637f3fe57d(_active_10263, ___D_reached_10250_new_10276_alt_10418, ___D_reached_10250_new_10276_in_dense_10421, __D_bucket_10228_prev_10262, __D_bucket_10228_prev_10264, __D_reached_10250_new_10276, __G_L_10231_stored_10429, __G_L_10231_stored_10442, __active_10263_use_dense_10406, __active_10265_alt_10450, _G_H_10234, _G_L_10231, _active_10265, _bucket_10246, _delta_10226, _hi_10249, _lo_10248, _start_10227, D, __active_10263_alt_10402, finch_size(_active_10263, 0), finch_size(_active_10263, 1))
                                else
                                    __active_10263_to_sparse_10416 = glam_release!(__active_10263_to_sparse_10416, glam_args)
                                end
                            else
                                __active_10263_alt_10402 = glam_release!(__active_10263_alt_10402, glam_args)
                                __active_10263_alt_10402 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(___D_reached_10250_new_10276_alt_10418, 0), finch_size(___D_reached_10250_new_10276_alt_10418, 1), ))
                                __lo_10248_local_16067 = Finch.Scalar{0.0, Float64}(0.0)
                                __hi_10249_local_16070 = Finch.Scalar{0.0, Float64}(0.0)
                                (___D_reached_10250_new_10276_alt_10418, ___D_reached_10250_new_10276_in_dense_10421, __D_bucket_10228_prev_10262, __D_bucket_10228_prev_10264, __D_reached_10250_new_10276, __G_L_10231_stored_10429, __G_L_10231_stored_10442, __active_10263_alt_10402, __active_10263_use_dense_10406, __active_10265_alt_10450, _G_H_10234, _G_L_10231, _active_10263, _active_10265, _bucket_10246, _delta_10226, _hi_10249, _lo_10248, _start_10227, D, ) = kernel_f07e34c3925441caaa68f57a382e00af(___D_reached_10250_new_10276_alt_10418, __D_bucket_10228_prev_10262, D, _lo_10248, _hi_10249, ___D_reached_10250_new_10276_in_dense_10421, __D_bucket_10228_prev_10264, __D_reached_10250_new_10276, __G_L_10231_stored_10429, __G_L_10231_stored_10442, __active_10263_use_dense_10406, __active_10265_alt_10450, _G_H_10234, _G_L_10231, _active_10263, _active_10265, _bucket_10246, _delta_10226, _start_10227, __active_10263_alt_10402, __lo_10248_local_16067, __hi_10249_local_16070, finch_size(___D_reached_10250_new_10276_alt_10418, 0), finch_size(___D_reached_10250_new_10276_alt_10418, 1))
                                __hi_10249_local_16070 = glam_release!(__hi_10249_local_16070, glam_args)
                                __lo_10248_local_16067 = glam_release!(__lo_10248_local_16067, glam_args)
                            end
                        end
                        __active_10263_in_dense_10405 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___D_reached_10250_new_10276_alt_10418, ___D_reached_10250_new_10276_in_dense_10421, __D_bucket_10228_prev_10262, __D_bucket_10228_prev_10264, __D_reached_10250_new_10276, __G_L_10231_stored_10429, __G_L_10231_stored_10442, __active_10263_alt_10402, __active_10263_in_dense_10405, __active_10263_use_dense_10406, __active_10265_alt_10450, _G_H_10234, _G_L_10231, _active_10263, _active_10265, _bucket_10246, _delta_10226, _hi_10249, _lo_10248, _start_10227, D, ) = kernel_e6cd7a7d118a4b15a21a42e2dd23e7bd(__active_10263_use_dense_10406, ___D_reached_10250_new_10276_alt_10418, ___D_reached_10250_new_10276_in_dense_10421, __D_bucket_10228_prev_10262, __D_bucket_10228_prev_10264, __D_reached_10250_new_10276, __G_L_10231_stored_10429, __G_L_10231_stored_10442, __active_10263_alt_10402, __active_10265_alt_10450, _G_H_10234, _G_L_10231, _active_10263, _active_10265, _bucket_10246, _delta_10226, _hi_10249, _lo_10248, _start_10227, D, __active_10263_in_dense_10405)
                        if __active_10263_use_dense_10406[]
                            __active_10263_use_dense_10406 = glam_release!(__active_10263_use_dense_10406, glam_args)
                            _changed_10277 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            __lo_10248_local_16277 = Finch.Scalar{0.0, Float64}(0.0)
                            __hi_10249_local_16280 = Finch.Scalar{0.0, Float64}(0.0)
                            __changed_10277_local_16283 = Finch.Scalar{false, Bool}(false)
                            (___D_reached_10250_new_10276_alt_10418, ___D_reached_10250_new_10276_in_dense_10421, __D_bucket_10228_prev_10262, __D_bucket_10228_prev_10264, __D_reached_10250_new_10276, __G_L_10231_stored_10429, __G_L_10231_stored_10442, __active_10263_alt_10402, __active_10263_in_dense_10405, __active_10265_alt_10450, _G_H_10234, _G_L_10231, _active_10263, _active_10265, _bucket_10246, _changed_10277, _delta_10226, _hi_10249, _lo_10248, _start_10227, D, ) = kernel_1e980b7715a84549b5204ac4994ffa84(_active_10263, D, _lo_10248, _hi_10249, __D_bucket_10228_prev_10262, ___D_reached_10250_new_10276_alt_10418, ___D_reached_10250_new_10276_in_dense_10421, __D_bucket_10228_prev_10264, __D_reached_10250_new_10276, __G_L_10231_stored_10429, __G_L_10231_stored_10442, __active_10263_alt_10402, __active_10263_in_dense_10405, __active_10265_alt_10450, _G_H_10234, _G_L_10231, _active_10265, _bucket_10246, _delta_10226, _start_10227, _changed_10277, __lo_10248_local_16277, __hi_10249_local_16280, __changed_10277_local_16283, finch_size(_active_10263, 0), finch_size(_active_10263, 1))
                            __changed_10277_local_16283 = glam_release!(__changed_10277_local_16283, glam_args)
                            __hi_10249_local_16280 = glam_release!(__hi_10249_local_16280, glam_args)
                            __lo_10248_local_16277 = glam_release!(__lo_10248_local_16277, glam_args)
                        else
                            __active_10263_use_dense_10406 = glam_release!(__active_10263_use_dense_10406, glam_args)
                            _changed_10277 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            __lo_10248_local_16354 = Finch.Scalar{0.0, Float64}(0.0)
                            __hi_10249_local_16357 = Finch.Scalar{0.0, Float64}(0.0)
                            __changed_10277_local_16360 = Finch.Scalar{false, Bool}(false)
                            (___D_reached_10250_new_10276_alt_10418, ___D_reached_10250_new_10276_in_dense_10421, __D_bucket_10228_prev_10262, __D_bucket_10228_prev_10264, __D_reached_10250_new_10276, __G_L_10231_stored_10429, __G_L_10231_stored_10442, __active_10263_alt_10402, __active_10263_in_dense_10405, __active_10265_alt_10450, _G_H_10234, _G_L_10231, _active_10263, _active_10265, _bucket_10246, _changed_10277, _delta_10226, _hi_10249, _lo_10248, _start_10227, D, ) = kernel_dd659446cf294fadad01014ef041e414(__active_10263_alt_10402, D, _lo_10248, _hi_10249, __D_bucket_10228_prev_10262, ___D_reached_10250_new_10276_alt_10418, ___D_reached_10250_new_10276_in_dense_10421, __D_bucket_10228_prev_10264, __D_reached_10250_new_10276, __G_L_10231_stored_10429, __G_L_10231_stored_10442, __active_10263_in_dense_10405, __active_10265_alt_10450, _G_H_10234, _G_L_10231, _active_10263, _active_10265, _bucket_10246, _delta_10226, _start_10227, _changed_10277, __lo_10248_local_16354, __hi_10249_local_16357, __changed_10277_local_16360, finch_size(__active_10263_alt_10402, 0), finch_size(__active_10263_alt_10402, 1))
                            __changed_10277_local_16360 = glam_release!(__changed_10277_local_16360, glam_args)
                            __hi_10249_local_16357 = glam_release!(__hi_10249_local_16357, glam_args)
                            __lo_10248_local_16354 = glam_release!(__lo_10248_local_16354, glam_args)
                        end
                    end
                    _changed_10277 = glam_release!(_changed_10277, glam_args)
                    __active_10263_in_alt_10417 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (___D_reached_10250_new_10276_alt_10418, ___D_reached_10250_new_10276_in_dense_10421, __D_bucket_10228_prev_10264, __D_reached_10250_new_10276, __G_L_10231_stored_10429, __G_L_10231_stored_10442, __active_10263_alt_10402, __active_10263_in_alt_10417, __active_10265_alt_10450, _G_H_10234, _G_L_10231, _active_10265, _bucket_10246, _delta_10226, _hi_10249, _lo_10248, _start_10227, D, ) = kernel_5b157446774148c19d537d51ab76fd9c(__active_10263_in_dense_10405, ___D_reached_10250_new_10276_alt_10418, ___D_reached_10250_new_10276_in_dense_10421, __D_bucket_10228_prev_10264, __D_reached_10250_new_10276, __G_L_10231_stored_10429, __G_L_10231_stored_10442, __active_10263_alt_10402, __active_10265_alt_10450, _G_H_10234, _G_L_10231, _active_10265, _bucket_10246, _delta_10226, _hi_10249, _lo_10248, _start_10227, D, __active_10263_in_alt_10417)
                    __D_bucket_10228_prev_10262 = glam_release!(__D_bucket_10228_prev_10262, glam_args)
                    __active_10263_in_dense_10405 = glam_release!(__active_10263_in_dense_10405, glam_args)
                    __active_10263_nnz_count_10357 = glam_release!(__active_10263_nnz_count_10357, glam_args)
                    _active_10263 = glam_release!(_active_10263, glam_args)
                    if __active_10263_in_alt_10417[]
                        __active_10263_in_alt_10417 = glam_release!(__active_10263_in_alt_10417, glam_args)
                    else
                        __active_10263_in_alt_10417 = glam_release!(__active_10263_in_alt_10417, glam_args)
                    end
                    ___D_reached_10250_new_10276_in_alt_10449 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (___D_reached_10250_new_10276_alt_10418, ___D_reached_10250_new_10276_in_alt_10449, __D_bucket_10228_prev_10264, __D_reached_10250_new_10276, __G_L_10231_stored_10429, __G_L_10231_stored_10442, __active_10263_alt_10402, __active_10265_alt_10450, _G_H_10234, _G_L_10231, _active_10265, _bucket_10246, _delta_10226, _hi_10249, _lo_10248, _start_10227, D, ) = kernel_3bc7c4df6a2741c883fbb7a2eeb70d1e(___D_reached_10250_new_10276_in_dense_10421, ___D_reached_10250_new_10276_alt_10418, __D_bucket_10228_prev_10264, __D_reached_10250_new_10276, __G_L_10231_stored_10429, __G_L_10231_stored_10442, __active_10263_alt_10402, __active_10265_alt_10450, _G_H_10234, _G_L_10231, _active_10265, _bucket_10246, _delta_10226, _hi_10249, _lo_10248, _start_10227, D, ___D_reached_10250_new_10276_in_alt_10449)
                    ___D_reached_10250_new_10276_in_dense_10421 = glam_release!(___D_reached_10250_new_10276_in_dense_10421, glam_args)
                    if ___D_reached_10250_new_10276_in_alt_10449[]
                        ___D_reached_10250_new_10276_in_alt_10449 = glam_release!(___D_reached_10250_new_10276_in_alt_10449, glam_args)
                        ___D_reached_10250_new_10276_nnz_count_10422 = glam_release!(___D_reached_10250_new_10276_nnz_count_10422, glam_args)
                        __D_reached_10250_new_10276 = glam_release!(__D_reached_10250_new_10276, glam_args)
                        __D_reached_10250_new_10276 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(___D_reached_10250_new_10276_alt_10418, 0), finch_size(___D_reached_10250_new_10276_alt_10418, 1), ))
                        ___D_reached_10250_new_10276_nnz_count_10422 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        ____D_reached_10250_new_10276_nnz_count_10422_local_16471 = Finch.Scalar{0, Int64}(0)
                        (___D_reached_10250_new_10276_alt_10418, __D_bucket_10228_prev_10264, __D_reached_10250_new_10276, __G_L_10231_stored_10429, __G_L_10231_stored_10442, __active_10263_alt_10402, __active_10265_alt_10450, _G_H_10234, _G_L_10231, _active_10265, _bucket_10246, _delta_10226, _hi_10249, _lo_10248, _start_10227, D, ___D_reached_10250_new_10276_nnz_count_10422, ) = kernel_bcf871e0dc4e4231a7177484be8ea3ee(___D_reached_10250_new_10276_alt_10418, __D_bucket_10228_prev_10264, __G_L_10231_stored_10429, __G_L_10231_stored_10442, __active_10263_alt_10402, __active_10265_alt_10450, _G_H_10234, _G_L_10231, _active_10265, _bucket_10246, _delta_10226, _hi_10249, _lo_10248, _start_10227, D, __D_reached_10250_new_10276, ___D_reached_10250_new_10276_nnz_count_10422, ____D_reached_10250_new_10276_nnz_count_10422_local_16471, finch_size(___D_reached_10250_new_10276_alt_10418, 0), finch_size(___D_reached_10250_new_10276_alt_10418, 1))
                        ____D_reached_10250_new_10276_nnz_count_10422_local_16471 = glam_release!(____D_reached_10250_new_10276_nnz_count_10422_local_16471, glam_args)
                    else
                        ___D_reached_10250_new_10276_in_alt_10449 = glam_release!(___D_reached_10250_new_10276_in_alt_10449, glam_args)
                    end
                    _D_bucket_10228 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                    __lo_10248_local_16530 = Finch.Scalar{0.0, Float64}(0.0)
                    __hi_10249_local_16533 = Finch.Scalar{0.0, Float64}(0.0)
                    (___D_reached_10250_new_10276_alt_10418, __D_bucket_10228_prev_10264, __D_reached_10250_new_10276, __G_L_10231_stored_10429, __G_L_10231_stored_10442, __active_10263_alt_10402, __active_10265_alt_10450, _D_bucket_10228, _G_H_10234, _G_L_10231, _active_10265, _bucket_10246, _delta_10226, _start_10227, D, ) = kernel_1d090a0cb0034999bf188eeb399cf7cc(D, _lo_10248, _hi_10249, ___D_reached_10250_new_10276_alt_10418, __D_bucket_10228_prev_10264, __D_reached_10250_new_10276, __G_L_10231_stored_10429, __G_L_10231_stored_10442, __active_10263_alt_10402, __active_10265_alt_10450, _G_H_10234, _G_L_10231, _active_10265, _bucket_10246, _delta_10226, _start_10227, _D_bucket_10228, __lo_10248_local_16530, __hi_10249_local_16533, finch_size(D, 0), finch_size(D, 1))
                    __hi_10249_local_16533 = glam_release!(__hi_10249_local_16533, glam_args)
                    __lo_10248_local_16530 = glam_release!(__lo_10248_local_16530, glam_args)
                    _hi_10249 = glam_release!(_hi_10249, glam_args)
                    _lo_10248 = glam_release!(_lo_10248, glam_args)
                    __active_10265_size_10456 = glam_size(_active_10265, 0)
                    __active_10265_size_10457 = glam_size(_active_10265, 1)
                    __D_bucket_10228_stored_10458 = glam_dimension_size(_D_bucket_10228, 0)
                    __D_bucket_10228_stored_10459 = glam_dimension_size(_D_bucket_10228, 1)
                    __active_10265_est_10460 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __active_10265_use_dense_10455 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (___D_reached_10250_new_10276_alt_10418, __D_bucket_10228_prev_10264, __D_reached_10250_new_10276, __G_L_10231_stored_10429, __G_L_10231_stored_10442, __active_10263_alt_10402, __active_10265_alt_10450, __active_10265_use_dense_10455, _D_bucket_10228, _G_H_10234, _G_L_10231, _active_10265, _bucket_10246, _delta_10226, _start_10227, D, ) = kernel_f2688d26aae94ccb9d36bf80760e2a13(__D_bucket_10228_stored_10458, __D_bucket_10228_stored_10459, __active_10265_size_10456, __active_10265_size_10457, ___D_reached_10250_new_10276_alt_10418, __D_bucket_10228_prev_10264, __D_reached_10250_new_10276, __G_L_10231_stored_10429, __G_L_10231_stored_10442, __active_10263_alt_10402, __active_10265_alt_10450, _D_bucket_10228, _G_H_10234, _G_L_10231, _active_10265, _bucket_10246, _delta_10226, _start_10227, D, __active_10265_est_10460, __active_10265_use_dense_10455)
                    __D_bucket_10228_stored_10458 = glam_release!(__D_bucket_10228_stored_10458, glam_args)
                    __D_bucket_10228_stored_10459 = glam_release!(__D_bucket_10228_stored_10459, glam_args)
                    __active_10265_est_10460 = glam_release!(__active_10265_est_10460, glam_args)
                    __active_10265_size_10456 = glam_release!(__active_10265_size_10456, glam_args)
                    __active_10265_size_10457 = glam_release!(__active_10265_size_10457, glam_args)
                    if __active_10265_use_dense_10455[]
                        _active_10265 = glam_release!(_active_10265, glam_args)
                        _active_10265 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__D_bucket_10228_prev_10264, 0), finch_size(__D_bucket_10228_prev_10264, 1), ))
                        __active_10265_nnz_count_10454 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        ___active_10265_nnz_count_10454_local_16652 = Finch.Scalar{0, Int64}(0)
                        (___D_reached_10250_new_10276_alt_10418, __D_bucket_10228_prev_10264, __D_reached_10250_new_10276, __G_L_10231_stored_10429, __G_L_10231_stored_10442, __active_10263_alt_10402, __active_10265_alt_10450, _D_bucket_10228, _G_H_10234, _G_L_10231, _active_10265, _bucket_10246, _delta_10226, _start_10227, D, __active_10265_nnz_count_10454, ) = kernel_1f35edce4e894a679ccb00a615589cf8(__D_bucket_10228_prev_10264, _D_bucket_10228, ___D_reached_10250_new_10276_alt_10418, __D_reached_10250_new_10276, __G_L_10231_stored_10429, __G_L_10231_stored_10442, __active_10263_alt_10402, __active_10265_alt_10450, _G_H_10234, _G_L_10231, _bucket_10246, _delta_10226, _start_10227, D, _active_10265, __active_10265_nnz_count_10454, ___active_10265_nnz_count_10454_local_16652, finch_size(__D_bucket_10228_prev_10264, 0), finch_size(__D_bucket_10228_prev_10264, 1))
                        ___active_10265_nnz_count_10454_local_16652 = glam_release!(___active_10265_nnz_count_10454_local_16652, glam_args)
                        __active_10265_use_dense_10455 = glam_release!(__active_10265_use_dense_10455, glam_args)
                        __active_10265_stored_10461 = glam_nnz(_active_10265, __active_10265_nnz_count_10454, 0)
                        __active_10265_stored_10462 = glam_nnz(_active_10265, __active_10265_nnz_count_10454, 1)
                        __active_10265_nnz_count_10454 = glam_release!(__active_10265_nnz_count_10454, glam_args)
                        __active_10265_size_10463 = glam_size(_active_10265, 0)
                        __active_10265_size_10464 = glam_size(_active_10265, 1)
                        __active_10265_use_dense_10455 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __active_10265_to_sparse_10465 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___D_reached_10250_new_10276_alt_10418, __D_bucket_10228_prev_10264, __D_reached_10250_new_10276, __G_L_10231_stored_10429, __G_L_10231_stored_10442, __active_10263_alt_10402, __active_10265_alt_10450, __active_10265_to_sparse_10465, __active_10265_use_dense_10455, _D_bucket_10228, _G_H_10234, _G_L_10231, _active_10265, _bucket_10246, _delta_10226, _start_10227, D, ) = kernel_73d462ffa9c34417a5d20b0571df28f7(__active_10265_stored_10461, __active_10265_stored_10462, __active_10265_size_10463, __active_10265_size_10464, ___D_reached_10250_new_10276_alt_10418, __D_bucket_10228_prev_10264, __D_reached_10250_new_10276, __G_L_10231_stored_10429, __G_L_10231_stored_10442, __active_10263_alt_10402, __active_10265_alt_10450, _D_bucket_10228, _G_H_10234, _G_L_10231, _active_10265, _bucket_10246, _delta_10226, _start_10227, D, __active_10265_use_dense_10455, __active_10265_to_sparse_10465)
                        __active_10265_size_10463 = glam_release!(__active_10265_size_10463, glam_args)
                        __active_10265_size_10464 = glam_release!(__active_10265_size_10464, glam_args)
                        __active_10265_stored_10461 = glam_release!(__active_10265_stored_10461, glam_args)
                        __active_10265_stored_10462 = glam_release!(__active_10265_stored_10462, glam_args)
                        if __active_10265_to_sparse_10465[]
                            __active_10265_to_sparse_10465 = glam_release!(__active_10265_to_sparse_10465, glam_args)
                            __active_10265_alt_10450 = glam_release!(__active_10265_alt_10450, glam_args)
                            __active_10265_alt_10450 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_10265, 0), finch_size(_active_10265, 1), ))
                            (___D_reached_10250_new_10276_alt_10418, __D_bucket_10228_prev_10264, __D_reached_10250_new_10276, __G_L_10231_stored_10429, __G_L_10231_stored_10442, __active_10263_alt_10402, __active_10265_alt_10450, __active_10265_use_dense_10455, _D_bucket_10228, _G_H_10234, _G_L_10231, _active_10265, _bucket_10246, _delta_10226, _start_10227, D, ) = kernel_607e933f0e724c058d970b5af718dd26(_active_10265, ___D_reached_10250_new_10276_alt_10418, __D_bucket_10228_prev_10264, __D_reached_10250_new_10276, __G_L_10231_stored_10429, __G_L_10231_stored_10442, __active_10263_alt_10402, __active_10265_use_dense_10455, _D_bucket_10228, _G_H_10234, _G_L_10231, _bucket_10246, _delta_10226, _start_10227, D, __active_10265_alt_10450, finch_size(_active_10265, 0), finch_size(_active_10265, 1))
                        else
                            __active_10265_to_sparse_10465 = glam_release!(__active_10265_to_sparse_10465, glam_args)
                        end
                    else
                        __active_10265_alt_10450 = glam_release!(__active_10265_alt_10450, glam_args)
                        __active_10265_alt_10450 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_bucket_10228_prev_10264, 0), finch_size(__D_bucket_10228_prev_10264, 1), ))
                        (___D_reached_10250_new_10276_alt_10418, __D_bucket_10228_prev_10264, __D_reached_10250_new_10276, __G_L_10231_stored_10429, __G_L_10231_stored_10442, __active_10263_alt_10402, __active_10265_alt_10450, __active_10265_use_dense_10455, _D_bucket_10228, _G_H_10234, _G_L_10231, _active_10265, _bucket_10246, _delta_10226, _start_10227, D, ) = kernel_e562b35bc42a428485823ea53fcc1299(__D_bucket_10228_prev_10264, _D_bucket_10228, ___D_reached_10250_new_10276_alt_10418, __D_reached_10250_new_10276, __G_L_10231_stored_10429, __G_L_10231_stored_10442, __active_10263_alt_10402, __active_10265_use_dense_10455, _G_H_10234, _G_L_10231, _active_10265, _bucket_10246, _delta_10226, _start_10227, D, __active_10265_alt_10450, finch_size(__D_bucket_10228_prev_10264, 0), finch_size(__D_bucket_10228_prev_10264, 1))
                    end
                    __active_10265_in_dense_10453 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (___D_reached_10250_new_10276_alt_10418, __D_bucket_10228_prev_10264, __D_reached_10250_new_10276, __G_L_10231_stored_10429, __G_L_10231_stored_10442, __active_10263_alt_10402, __active_10265_alt_10450, __active_10265_in_dense_10453, __active_10265_use_dense_10455, _D_bucket_10228, _G_H_10234, _G_L_10231, _active_10265, _bucket_10246, _delta_10226, _start_10227, D, ) = kernel_65a044da986e4c8e816c2828373aa962(__active_10265_use_dense_10455, ___D_reached_10250_new_10276_alt_10418, __D_bucket_10228_prev_10264, __D_reached_10250_new_10276, __G_L_10231_stored_10429, __G_L_10231_stored_10442, __active_10263_alt_10402, __active_10265_alt_10450, _D_bucket_10228, _G_H_10234, _G_L_10231, _active_10265, _bucket_10246, _delta_10226, _start_10227, D, __active_10265_in_dense_10453)
                    if __active_10265_use_dense_10455[]
                        __active_10265_use_dense_10455 = glam_release!(__active_10265_use_dense_10455, glam_args)
                        _D_reached_heavy_10253 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_10265, 0), finch_size(_G_H_10234, 1), ))
                        (___D_reached_10250_new_10276_alt_10418, __D_bucket_10228_prev_10264, __D_reached_10250_new_10276, __G_L_10231_stored_10429, __G_L_10231_stored_10442, __active_10263_alt_10402, __active_10265_alt_10450, __active_10265_in_dense_10453, _D_reached_heavy_10253, _G_H_10234, _G_L_10231, _active_10265, _bucket_10246, _delta_10226, _start_10227, D, ) = kernel_a05f64a331b24d09b60a95ac79495197(_active_10265, _D_bucket_10228, __D_bucket_10228_prev_10264, _G_H_10234, ___D_reached_10250_new_10276_alt_10418, __D_reached_10250_new_10276, __G_L_10231_stored_10429, __G_L_10231_stored_10442, __active_10263_alt_10402, __active_10265_alt_10450, __active_10265_in_dense_10453, _G_L_10231, _bucket_10246, _delta_10226, _start_10227, D, _D_reached_heavy_10253, finch_size(_active_10265, 0), finch_size(_active_10265, 1), finch_size(_G_H_10234, 1))
                        _D_bucket_10228 = glam_release!(_D_bucket_10228, glam_args)
                    else
                        __active_10265_use_dense_10455 = glam_release!(__active_10265_use_dense_10455, glam_args)
                        _D_reached_heavy_10253 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__active_10265_alt_10450, 0), finch_size(_G_H_10234, 1), ))
                        (___D_reached_10250_new_10276_alt_10418, __D_bucket_10228_prev_10264, __D_reached_10250_new_10276, __G_L_10231_stored_10429, __G_L_10231_stored_10442, __active_10263_alt_10402, __active_10265_alt_10450, __active_10265_in_dense_10453, _D_reached_heavy_10253, _G_H_10234, _G_L_10231, _active_10265, _bucket_10246, _delta_10226, _start_10227, D, ) = kernel_7c2ce9c886d644f4b62ab54bc19e0926(__active_10265_alt_10450, _D_bucket_10228, __D_bucket_10228_prev_10264, _G_H_10234, ___D_reached_10250_new_10276_alt_10418, __D_reached_10250_new_10276, __G_L_10231_stored_10429, __G_L_10231_stored_10442, __active_10263_alt_10402, __active_10265_in_dense_10453, _G_L_10231, _active_10265, _bucket_10246, _delta_10226, _start_10227, D, _D_reached_heavy_10253, finch_size(__active_10265_alt_10450, 0), finch_size(__active_10265_alt_10450, 1), finch_size(_G_H_10234, 1))
                        _D_bucket_10228 = glam_release!(_D_bucket_10228, glam_args)
                    end
                    _remaining_10247 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _condition_10256 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __bucket_10246_local_17061 = Finch.Scalar{0, Int64}(0)
                    __start_10227_local_17064 = Finch.Scalar{Inf, Float64}(Inf)
                    __delta_10226_local_17067 = Finch.Scalar{0.0, Float64}(0.0)
                    __remaining_10247_local_17070 = Finch.Scalar{0, Int64}(0)
                    (___D_reached_10250_new_10276_alt_10418, __D_bucket_10228_prev_10264, __D_reached_10250_new_10276, __G_L_10231_stored_10429, __G_L_10231_stored_10442, __active_10263_alt_10402, __active_10265_alt_10450, __active_10265_in_dense_10453, _G_H_10234, _G_L_10231, _active_10265, _bucket_10246, _condition_10256, _delta_10226, _start_10227, D, ) = kernel_d564e517158640c08ee52d92354baa3a(D, _D_reached_heavy_10253, _bucket_10246, _start_10227, _delta_10226, ___D_reached_10250_new_10276_alt_10418, __D_bucket_10228_prev_10264, __D_reached_10250_new_10276, __G_L_10231_stored_10429, __G_L_10231_stored_10442, __active_10263_alt_10402, __active_10265_alt_10450, __active_10265_in_dense_10453, _G_H_10234, _G_L_10231, _active_10265, _remaining_10247, _condition_10256, __bucket_10246_local_17061, __start_10227_local_17064, __delta_10226_local_17067, __remaining_10247_local_17070, finch_size(D, 0), finch_size(D, 1))
                    __bucket_10246_local_17061 = glam_release!(__bucket_10246_local_17061, glam_args)
                    __delta_10226_local_17067 = glam_release!(__delta_10226_local_17067, glam_args)
                    __remaining_10247_local_17070 = glam_release!(__remaining_10247_local_17070, glam_args)
                    __start_10227_local_17064 = glam_release!(__start_10227_local_17064, glam_args)
                    _D_reached_heavy_10253 = glam_release!(_D_reached_heavy_10253, glam_args)
                    _remaining_10247 = glam_release!(_remaining_10247, glam_args)
                end
                _condition_10256 = glam_release!(_condition_10256, glam_args)
                __active_10265_in_alt_10466 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__active_10265_in_alt_10466, D, ) = kernel_cff8081385a0416a892cd4371b90ab63(__active_10265_in_dense_10453, D, __active_10265_in_alt_10466)
                ___D_reached_10250_new_10276_alt_10418 = glam_release!(___D_reached_10250_new_10276_alt_10418, glam_args)
                ___D_reached_10250_new_10276_nnz_count_10422 = glam_release!(___D_reached_10250_new_10276_nnz_count_10422, glam_args)
                __D_bucket_10228_prev_10264 = glam_release!(__D_bucket_10228_prev_10264, glam_args)
                __D_reached_10250_new_10276 = glam_release!(__D_reached_10250_new_10276, glam_args)
                __G_L_10231_stored_10429 = glam_release!(__G_L_10231_stored_10429, glam_args)
                __G_L_10231_stored_10442 = glam_release!(__G_L_10231_stored_10442, glam_args)
                __active_10263_alt_10402 = glam_release!(__active_10263_alt_10402, glam_args)
                __active_10265_alt_10450 = glam_release!(__active_10265_alt_10450, glam_args)
                __active_10265_in_dense_10453 = glam_release!(__active_10265_in_dense_10453, glam_args)
                _G_H_10234 = glam_release!(_G_H_10234, glam_args)
                _G_L_10231 = glam_release!(_G_L_10231, glam_args)
                _active_10265 = glam_release!(_active_10265, glam_args)
                _bucket_10246 = glam_release!(_bucket_10246, glam_args)
                _delta_10226 = glam_release!(_delta_10226, glam_args)
                _start_10227 = glam_release!(_start_10227, glam_args)
                if __active_10265_in_alt_10466[]
                    __active_10265_in_alt_10466 = glam_release!(__active_10265_in_alt_10466, glam_args)
                else
                    __active_10265_in_alt_10466 = glam_release!(__active_10265_in_alt_10466, glam_args)
                end
                break
            end
            _condition_10256 = glam_release!(_condition_10256, glam_args)
            _D_reached_10250 = glam_release!(_D_reached_10250, glam_args)
            _G_H_10234 = glam_release!(_G_H_10234, glam_args)
            _G_L_10231 = glam_release!(_G_L_10231, glam_args)
            _bucket_10246 = glam_release!(_bucket_10246, glam_args)
            _delta_10226 = glam_release!(_delta_10226, glam_args)
            _start_10227 = glam_release!(_start_10227, glam_args)
        end
    else
        _condition_10259 = glam_release!(_condition_10259, glam_args)
        _active_10267 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
        _D_prev_10266 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
        __active_10267_nnz_count_10471 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
        ___active_10267_nnz_count_10471_local_10588 = Finch.Scalar{0, Int64}(0)
        (_D_prev_10266, _active_10267, D, D_new, G, __active_10267_nnz_count_10471, ) = kernel_8cb760c519734889bf537496b17e7522(D, D_new, G, _active_10267, _D_prev_10266, __active_10267_nnz_count_10471, ___active_10267_nnz_count_10471_local_10588, finch_size(D, 0), finch_size(D, 1))
        ___active_10267_nnz_count_10471_local_10588 = glam_release!(___active_10267_nnz_count_10471_local_10588, glam_args)
        _init_arg_10302 = glam_size(D_new, 0)
        _init_arg_10303 = glam_size(D_new, 1)
        D_new = glam_release!(D_new, glam_args)
        _D_new_new_10296 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_10302[]) * Int(_init_arg_10303[]))), Int(_init_arg_10303[])), Int(_init_arg_10302[])))
        _init_arg_10302 = glam_release!(_init_arg_10302, glam_args)
        _init_arg_10303 = glam_release!(_init_arg_10303, glam_args)
        __D_new_new_10296_nnz_count_10490 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
        _changed_10297 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_D_new_new_10296, _D_prev_10266, _active_10267, _changed_10297, D, G, ) = kernel_4c8a4e909b7948dbab823859054d4ffb(_D_new_new_10296, _D_prev_10266, _active_10267, D, G, _changed_10297)
        _init_arg_10468 = glam_size(_active_10267, 0)
        _init_arg_10469 = glam_size(_active_10267, 1)
        __active_10267_alt_10467 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_10468[]) * Int(_init_arg_10469[]))), Int(_init_arg_10469[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_10468[]) + 1)), zeros(Bool, Int(_init_arg_10468[]) * Int(_init_arg_10469[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_10468[])))
        _init_arg_10468 = glam_release!(_init_arg_10468, glam_args)
        _init_arg_10469 = glam_release!(_init_arg_10469, glam_args)
        __active_10267_in_dense_10470 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (__active_10267_alt_10467, __active_10267_in_dense_10470, _D_new_new_10296, _D_prev_10266, _active_10267, _changed_10297, D, G, ) = kernel_9fd6b763b14849f18dd0204c919771da(__active_10267_alt_10467, _D_new_new_10296, _D_prev_10266, _active_10267, _changed_10297, D, G, __active_10267_in_dense_10470)
        _init_arg_10487 = glam_size(_D_new_new_10296, 0)
        _init_arg_10488 = glam_size(_D_new_new_10296, 1)
        __D_new_new_10296_alt_10486 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_10487[]) * Int(_init_arg_10488[]))), Int(_init_arg_10488[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_10487[]) + 1)), zeros(Bool, Int(_init_arg_10487[]) * Int(_init_arg_10488[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_10487[])))
        _init_arg_10487 = glam_release!(_init_arg_10487, glam_args)
        _init_arg_10488 = glam_release!(_init_arg_10488, glam_args)
        __D_new_new_10296_in_dense_10489 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (__D_new_new_10296_alt_10486, __D_new_new_10296_in_dense_10489, __active_10267_alt_10467, __active_10267_in_dense_10470, _D_new_new_10296, _D_prev_10266, _active_10267, _changed_10297, D, G, ) = kernel_82a255d2d23e4590af3a29b8c30d85da(__D_new_new_10296_alt_10486, __active_10267_alt_10467, __active_10267_in_dense_10470, _D_new_new_10296, _D_prev_10266, _active_10267, _changed_10297, D, G, __D_new_new_10296_in_dense_10489)
        _G_stored_10497 = glam_dimension_size(G, 1)
        _G_stored_10510 = glam_dimension_size(G, 1)
        while _changed_10297[]
            _changed_10297 = glam_release!(_changed_10297, glam_args)
            __D_new_new_10296_in_dense_10489 = glam_release!(__D_new_new_10296_in_dense_10489, glam_args)
            if __active_10267_in_dense_10470[]
                __active_10267_in_dense_10470 = glam_release!(__active_10267_in_dense_10470, glam_args)
                __D_new_new_10296_size_10492 = glam_size(_D_new_new_10296, 0)
                __D_new_new_10296_size_10493 = glam_size(_D_new_new_10296, 1)
                __active_10267_stored_10494 = glam_nnz(_active_10267, __active_10267_nnz_count_10471, 0)
                __active_10267_stored_10495 = glam_nnz(_active_10267, __active_10267_nnz_count_10471, 1)
                _G_size_10496 = glam_size(G, 0)
                __D_new_new_10296_est_10498 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __D_new_new_10296_use_dense_10491 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_new_new_10296_alt_10486, __D_new_new_10296_use_dense_10491, __active_10267_alt_10467, _D_new_new_10296, _D_prev_10266, _G_stored_10497, _G_stored_10510, _active_10267, D, G, ) = kernel_20cc74b959db45048b70caed3c3d0cff(__active_10267_stored_10494, __active_10267_stored_10495, _G_size_10496, _G_stored_10497, __D_new_new_10296_size_10492, __D_new_new_10296_size_10493, __D_new_new_10296_alt_10486, __active_10267_alt_10467, _D_new_new_10296, _D_prev_10266, _G_stored_10510, _active_10267, D, G, __D_new_new_10296_est_10498, __D_new_new_10296_use_dense_10491)
                __D_new_new_10296_est_10498 = glam_release!(__D_new_new_10296_est_10498, glam_args)
                __D_new_new_10296_size_10492 = glam_release!(__D_new_new_10296_size_10492, glam_args)
                __D_new_new_10296_size_10493 = glam_release!(__D_new_new_10296_size_10493, glam_args)
                __active_10267_stored_10494 = glam_release!(__active_10267_stored_10494, glam_args)
                __active_10267_stored_10495 = glam_release!(__active_10267_stored_10495, glam_args)
                _G_size_10496 = glam_release!(_G_size_10496, glam_args)
                if __D_new_new_10296_use_dense_10491[]
                    __D_new_new_10296_nnz_count_10490 = glam_release!(__D_new_new_10296_nnz_count_10490, glam_args)
                    _D_new_new_10296 = glam_release!(_D_new_new_10296, glam_args)
                    _D_new_new_10296 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_active_10267, 0), finch_size(G, 1), ))
                    __D_new_new_10296_nnz_count_10490 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    ___D_new_new_10296_nnz_count_10490_local_17252 = Finch.Scalar{0, Int64}(0)
                    (__D_new_new_10296_alt_10486, __active_10267_alt_10467, _D_new_new_10296, _D_prev_10266, _G_stored_10497, _G_stored_10510, _active_10267, D, G, __D_new_new_10296_nnz_count_10490, ) = kernel_7d87345e8d734519847d1346f6030c28(_active_10267, G, __D_new_new_10296_alt_10486, __active_10267_alt_10467, _D_prev_10266, _G_stored_10497, _G_stored_10510, D, _D_new_new_10296, __D_new_new_10296_nnz_count_10490, ___D_new_new_10296_nnz_count_10490_local_17252, finch_size(_active_10267, 0), finch_size(_active_10267, 1), finch_size(G, 1))
                    ___D_new_new_10296_nnz_count_10490_local_17252 = glam_release!(___D_new_new_10296_nnz_count_10490_local_17252, glam_args)
                    __D_new_new_10296_use_dense_10491 = glam_release!(__D_new_new_10296_use_dense_10491, glam_args)
                    __D_new_new_10296_stored_10499 = glam_nnz(_D_new_new_10296, __D_new_new_10296_nnz_count_10490, 0)
                    __D_new_new_10296_stored_10500 = glam_nnz(_D_new_new_10296, __D_new_new_10296_nnz_count_10490, 1)
                    __D_new_new_10296_size_10501 = glam_size(_D_new_new_10296, 0)
                    __D_new_new_10296_size_10502 = glam_size(_D_new_new_10296, 1)
                    __D_new_new_10296_use_dense_10491 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __D_new_new_10296_to_sparse_10503 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_new_new_10296_alt_10486, __D_new_new_10296_to_sparse_10503, __D_new_new_10296_use_dense_10491, __active_10267_alt_10467, _D_new_new_10296, _D_prev_10266, _G_stored_10497, _G_stored_10510, _active_10267, D, G, ) = kernel_0266146a6b724fa5bb525d6fb3e63de1(__D_new_new_10296_stored_10499, __D_new_new_10296_stored_10500, __D_new_new_10296_size_10501, __D_new_new_10296_size_10502, __D_new_new_10296_alt_10486, __active_10267_alt_10467, _D_new_new_10296, _D_prev_10266, _G_stored_10497, _G_stored_10510, _active_10267, D, G, __D_new_new_10296_use_dense_10491, __D_new_new_10296_to_sparse_10503)
                    __D_new_new_10296_size_10501 = glam_release!(__D_new_new_10296_size_10501, glam_args)
                    __D_new_new_10296_size_10502 = glam_release!(__D_new_new_10296_size_10502, glam_args)
                    __D_new_new_10296_stored_10499 = glam_release!(__D_new_new_10296_stored_10499, glam_args)
                    __D_new_new_10296_stored_10500 = glam_release!(__D_new_new_10296_stored_10500, glam_args)
                    if __D_new_new_10296_to_sparse_10503[]
                        __D_new_new_10296_to_sparse_10503 = glam_release!(__D_new_new_10296_to_sparse_10503, glam_args)
                        __D_new_new_10296_alt_10486 = glam_release!(__D_new_new_10296_alt_10486, glam_args)
                        __D_new_new_10296_alt_10486 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_new_new_10296, 0), finch_size(_D_new_new_10296, 1), ))
                        (__D_new_new_10296_alt_10486, __D_new_new_10296_use_dense_10491, __active_10267_alt_10467, _D_new_new_10296, _D_prev_10266, _G_stored_10497, _G_stored_10510, _active_10267, D, G, ) = kernel_33ab7025b15b438b8861c51900c807eb(_D_new_new_10296, __D_new_new_10296_use_dense_10491, __active_10267_alt_10467, _D_prev_10266, _G_stored_10497, _G_stored_10510, _active_10267, D, G, __D_new_new_10296_alt_10486, finch_size(_D_new_new_10296, 0), finch_size(_D_new_new_10296, 1))
                    else
                        __D_new_new_10296_to_sparse_10503 = glam_release!(__D_new_new_10296_to_sparse_10503, glam_args)
                    end
                else
                    __D_new_new_10296_alt_10486 = glam_release!(__D_new_new_10296_alt_10486, glam_args)
                    __D_new_new_10296_alt_10486 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_10267, 0), finch_size(G, 1), ))
                    (__D_new_new_10296_alt_10486, __D_new_new_10296_use_dense_10491, __active_10267_alt_10467, _D_new_new_10296, _D_prev_10266, _G_stored_10497, _G_stored_10510, _active_10267, D, G, ) = kernel_0584fbc268b543b8b3daa6f67aa41129(_active_10267, G, __D_new_new_10296_use_dense_10491, __active_10267_alt_10467, _D_new_new_10296, _D_prev_10266, _G_stored_10497, _G_stored_10510, D, __D_new_new_10296_alt_10486, finch_size(_active_10267, 0), finch_size(_active_10267, 1), finch_size(G, 1))
                end
                __D_new_new_10296_in_dense_10489 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_new_new_10296_alt_10486, __D_new_new_10296_in_dense_10489, __active_10267_alt_10467, _D_new_new_10296, _D_prev_10266, _G_stored_10497, _G_stored_10510, _active_10267, D, G, ) = kernel_3d7ba78f63374f7ebafbc8d6911cdbee(__D_new_new_10296_use_dense_10491, __D_new_new_10296_alt_10486, __active_10267_alt_10467, _D_new_new_10296, _D_prev_10266, _G_stored_10497, _G_stored_10510, _active_10267, D, G, __D_new_new_10296_in_dense_10489)
                __D_new_new_10296_use_dense_10491 = glam_release!(__D_new_new_10296_use_dense_10491, glam_args)
            else
                __active_10267_in_dense_10470 = glam_release!(__active_10267_in_dense_10470, glam_args)
                __D_new_new_10296_size_10505 = glam_size(_D_new_new_10296, 0)
                __D_new_new_10296_size_10506 = glam_size(_D_new_new_10296, 1)
                ___active_10267_alt_10467_size_10507 = glam_size(__active_10267_alt_10467, 0)
                ___active_10267_alt_10467_stored_10508 = glam_dimension_size(__active_10267_alt_10467, 1)
                _G_size_10509 = glam_size(G, 0)
                __D_new_new_10296_est_10511 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __D_new_new_10296_use_dense_10504 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_new_new_10296_alt_10486, __D_new_new_10296_use_dense_10504, __active_10267_alt_10467, _D_new_new_10296, _D_prev_10266, _G_stored_10497, _G_stored_10510, _active_10267, D, G, ) = kernel_7f0be2d9039b476584296be1fa8e19a8(___active_10267_alt_10467_size_10507, ___active_10267_alt_10467_stored_10508, _G_size_10509, _G_stored_10510, __D_new_new_10296_size_10505, __D_new_new_10296_size_10506, __D_new_new_10296_alt_10486, __active_10267_alt_10467, _D_new_new_10296, _D_prev_10266, _G_stored_10497, _active_10267, D, G, __D_new_new_10296_est_10511, __D_new_new_10296_use_dense_10504)
                ___active_10267_alt_10467_size_10507 = glam_release!(___active_10267_alt_10467_size_10507, glam_args)
                ___active_10267_alt_10467_stored_10508 = glam_release!(___active_10267_alt_10467_stored_10508, glam_args)
                __D_new_new_10296_est_10511 = glam_release!(__D_new_new_10296_est_10511, glam_args)
                __D_new_new_10296_size_10505 = glam_release!(__D_new_new_10296_size_10505, glam_args)
                __D_new_new_10296_size_10506 = glam_release!(__D_new_new_10296_size_10506, glam_args)
                _G_size_10509 = glam_release!(_G_size_10509, glam_args)
                if __D_new_new_10296_use_dense_10504[]
                    __D_new_new_10296_nnz_count_10490 = glam_release!(__D_new_new_10296_nnz_count_10490, glam_args)
                    _D_new_new_10296 = glam_release!(_D_new_new_10296, glam_args)
                    _D_new_new_10296 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_10267_alt_10467, 0), finch_size(G, 1), ))
                    __D_new_new_10296_nnz_count_10490 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    ___D_new_new_10296_nnz_count_10490_local_17493 = Finch.Scalar{0, Int64}(0)
                    (__D_new_new_10296_alt_10486, __active_10267_alt_10467, _D_new_new_10296, _D_prev_10266, _G_stored_10497, _G_stored_10510, _active_10267, D, G, __D_new_new_10296_nnz_count_10490, ) = kernel_af0dd6d1ccf4431880bf41883433a160(__active_10267_alt_10467, G, __D_new_new_10296_alt_10486, _D_prev_10266, _G_stored_10497, _G_stored_10510, _active_10267, D, _D_new_new_10296, __D_new_new_10296_nnz_count_10490, ___D_new_new_10296_nnz_count_10490_local_17493, finch_size(__active_10267_alt_10467, 0), finch_size(__active_10267_alt_10467, 1), finch_size(G, 1))
                    ___D_new_new_10296_nnz_count_10490_local_17493 = glam_release!(___D_new_new_10296_nnz_count_10490_local_17493, glam_args)
                    __D_new_new_10296_use_dense_10504 = glam_release!(__D_new_new_10296_use_dense_10504, glam_args)
                    __D_new_new_10296_stored_10512 = glam_nnz(_D_new_new_10296, __D_new_new_10296_nnz_count_10490, 0)
                    __D_new_new_10296_stored_10513 = glam_nnz(_D_new_new_10296, __D_new_new_10296_nnz_count_10490, 1)
                    __D_new_new_10296_size_10514 = glam_size(_D_new_new_10296, 0)
                    __D_new_new_10296_size_10515 = glam_size(_D_new_new_10296, 1)
                    __D_new_new_10296_use_dense_10504 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __D_new_new_10296_to_sparse_10516 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_new_new_10296_alt_10486, __D_new_new_10296_to_sparse_10516, __D_new_new_10296_use_dense_10504, __active_10267_alt_10467, _D_new_new_10296, _D_prev_10266, _G_stored_10497, _G_stored_10510, _active_10267, D, G, ) = kernel_0266146a6b724fa5bb525d6fb3e63de1(__D_new_new_10296_stored_10512, __D_new_new_10296_stored_10513, __D_new_new_10296_size_10514, __D_new_new_10296_size_10515, __D_new_new_10296_alt_10486, __active_10267_alt_10467, _D_new_new_10296, _D_prev_10266, _G_stored_10497, _G_stored_10510, _active_10267, D, G, __D_new_new_10296_use_dense_10504, __D_new_new_10296_to_sparse_10516)
                    __D_new_new_10296_size_10514 = glam_release!(__D_new_new_10296_size_10514, glam_args)
                    __D_new_new_10296_size_10515 = glam_release!(__D_new_new_10296_size_10515, glam_args)
                    __D_new_new_10296_stored_10512 = glam_release!(__D_new_new_10296_stored_10512, glam_args)
                    __D_new_new_10296_stored_10513 = glam_release!(__D_new_new_10296_stored_10513, glam_args)
                    if __D_new_new_10296_to_sparse_10516[]
                        __D_new_new_10296_to_sparse_10516 = glam_release!(__D_new_new_10296_to_sparse_10516, glam_args)
                        __D_new_new_10296_alt_10486 = glam_release!(__D_new_new_10296_alt_10486, glam_args)
                        __D_new_new_10296_alt_10486 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_new_new_10296, 0), finch_size(_D_new_new_10296, 1), ))
                        (__D_new_new_10296_alt_10486, __D_new_new_10296_use_dense_10504, __active_10267_alt_10467, _D_new_new_10296, _D_prev_10266, _G_stored_10497, _G_stored_10510, _active_10267, D, G, ) = kernel_33ab7025b15b438b8861c51900c807eb(_D_new_new_10296, __D_new_new_10296_use_dense_10504, __active_10267_alt_10467, _D_prev_10266, _G_stored_10497, _G_stored_10510, _active_10267, D, G, __D_new_new_10296_alt_10486, finch_size(_D_new_new_10296, 0), finch_size(_D_new_new_10296, 1))
                    else
                        __D_new_new_10296_to_sparse_10516 = glam_release!(__D_new_new_10296_to_sparse_10516, glam_args)
                    end
                else
                    __D_new_new_10296_alt_10486 = glam_release!(__D_new_new_10296_alt_10486, glam_args)
                    __D_new_new_10296_alt_10486 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__active_10267_alt_10467, 0), finch_size(G, 1), ))
                    (__D_new_new_10296_alt_10486, __D_new_new_10296_use_dense_10504, __active_10267_alt_10467, _D_new_new_10296, _D_prev_10266, _G_stored_10497, _G_stored_10510, _active_10267, D, G, ) = kernel_5f5551ef98844b2eb586b304ba173ac1(__active_10267_alt_10467, G, __D_new_new_10296_use_dense_10504, _D_new_new_10296, _D_prev_10266, _G_stored_10497, _G_stored_10510, _active_10267, D, __D_new_new_10296_alt_10486, finch_size(__active_10267_alt_10467, 0), finch_size(__active_10267_alt_10467, 1), finch_size(G, 1))
                end
                __D_new_new_10296_in_dense_10489 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_new_new_10296_alt_10486, __D_new_new_10296_in_dense_10489, __active_10267_alt_10467, _D_new_new_10296, _D_prev_10266, _G_stored_10497, _G_stored_10510, _active_10267, D, G, ) = kernel_3d7ba78f63374f7ebafbc8d6911cdbee(__D_new_new_10296_use_dense_10504, __D_new_new_10296_alt_10486, __active_10267_alt_10467, _D_new_new_10296, _D_prev_10266, _G_stored_10497, _G_stored_10510, _active_10267, D, G, __D_new_new_10296_in_dense_10489)
                __D_new_new_10296_use_dense_10504 = glam_release!(__D_new_new_10296_use_dense_10504, glam_args)
            end
            if __D_new_new_10296_in_dense_10489[]
                (__D_new_new_10296_alt_10486, __D_new_new_10296_in_dense_10489, __active_10267_alt_10467, _D_new_new_10296, _D_prev_10266, _G_stored_10497, _G_stored_10510, _active_10267, D, G, ) = kernel_72840b30275e4e00a8b51410db6524dd(D, _D_new_new_10296, __D_new_new_10296_alt_10486, __D_new_new_10296_in_dense_10489, __active_10267_alt_10467, _D_prev_10266, _G_stored_10497, _G_stored_10510, _active_10267, G, finch_size(D, 0), finch_size(D, 1))
                __active_10267_size_10473 = glam_size(_active_10267, 0)
                __active_10267_size_10474 = glam_size(_active_10267, 1)
                _D_stored_10475 = glam_dimension_size(D, 0)
                _D_stored_10476 = glam_dimension_size(D, 1)
                __D_new_new_10296_stored_10477 = glam_nnz(_D_new_new_10296, __D_new_new_10296_nnz_count_10490, 0)
                __D_new_new_10296_stored_10478 = glam_nnz(_D_new_new_10296, __D_new_new_10296_nnz_count_10490, 1)
                __active_10267_est_10479 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __active_10267_use_dense_10472 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_new_new_10296_alt_10486, __D_new_new_10296_in_dense_10489, __active_10267_alt_10467, __active_10267_use_dense_10472, _D_new_new_10296, _D_prev_10266, _G_stored_10497, _G_stored_10510, _active_10267, D, G, ) = kernel_ee6652b5778e42a8ab03a5e7786716a8(_D_stored_10475, _D_stored_10476, __D_new_new_10296_stored_10477, __D_new_new_10296_stored_10478, __active_10267_size_10473, __active_10267_size_10474, __D_new_new_10296_alt_10486, __D_new_new_10296_in_dense_10489, __active_10267_alt_10467, _D_new_new_10296, _D_prev_10266, _G_stored_10497, _G_stored_10510, _active_10267, D, G, __active_10267_est_10479, __active_10267_use_dense_10472)
                __D_new_new_10296_stored_10477 = glam_release!(__D_new_new_10296_stored_10477, glam_args)
                __D_new_new_10296_stored_10478 = glam_release!(__D_new_new_10296_stored_10478, glam_args)
                __active_10267_est_10479 = glam_release!(__active_10267_est_10479, glam_args)
                __active_10267_size_10473 = glam_release!(__active_10267_size_10473, glam_args)
                __active_10267_size_10474 = glam_release!(__active_10267_size_10474, glam_args)
                _D_stored_10475 = glam_release!(_D_stored_10475, glam_args)
                _D_stored_10476 = glam_release!(_D_stored_10476, glam_args)
                if __active_10267_use_dense_10472[]
                    __active_10267_nnz_count_10471 = glam_release!(__active_10267_nnz_count_10471, glam_args)
                    _active_10267 = glam_release!(_active_10267, glam_args)
                    _active_10267 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_new_new_10296, 0), finch_size(_D_new_new_10296, 1), ))
                    __active_10267_nnz_count_10471 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    ___active_10267_nnz_count_10471_local_17847 = Finch.Scalar{0, Int64}(0)
                    (__D_new_new_10296_alt_10486, __D_new_new_10296_in_dense_10489, __active_10267_alt_10467, _D_new_new_10296, _D_prev_10266, _G_stored_10497, _G_stored_10510, _active_10267, D, G, __active_10267_nnz_count_10471, ) = kernel_9263341f285d42259635e1c7ba637c2c(_D_new_new_10296, _D_prev_10266, D, __D_new_new_10296_alt_10486, __D_new_new_10296_in_dense_10489, __active_10267_alt_10467, _G_stored_10497, _G_stored_10510, G, _active_10267, __active_10267_nnz_count_10471, ___active_10267_nnz_count_10471_local_17847, finch_size(_D_new_new_10296, 0), finch_size(_D_new_new_10296, 1))
                    ___active_10267_nnz_count_10471_local_17847 = glam_release!(___active_10267_nnz_count_10471_local_17847, glam_args)
                    __active_10267_use_dense_10472 = glam_release!(__active_10267_use_dense_10472, glam_args)
                    __active_10267_stored_10480 = glam_nnz(_active_10267, __active_10267_nnz_count_10471, 0)
                    __active_10267_stored_10481 = glam_nnz(_active_10267, __active_10267_nnz_count_10471, 1)
                    __active_10267_size_10482 = glam_size(_active_10267, 0)
                    __active_10267_size_10483 = glam_size(_active_10267, 1)
                    __active_10267_use_dense_10472 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __active_10267_to_sparse_10484 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_new_new_10296_alt_10486, __D_new_new_10296_in_dense_10489, __active_10267_alt_10467, __active_10267_to_sparse_10484, __active_10267_use_dense_10472, _D_new_new_10296, _D_prev_10266, _G_stored_10497, _G_stored_10510, _active_10267, D, G, ) = kernel_b03c7fdad8494559a0c1034244a792a3(__active_10267_stored_10480, __active_10267_stored_10481, __active_10267_size_10482, __active_10267_size_10483, __D_new_new_10296_alt_10486, __D_new_new_10296_in_dense_10489, __active_10267_alt_10467, _D_new_new_10296, _D_prev_10266, _G_stored_10497, _G_stored_10510, _active_10267, D, G, __active_10267_use_dense_10472, __active_10267_to_sparse_10484)
                    __active_10267_size_10482 = glam_release!(__active_10267_size_10482, glam_args)
                    __active_10267_size_10483 = glam_release!(__active_10267_size_10483, glam_args)
                    __active_10267_stored_10480 = glam_release!(__active_10267_stored_10480, glam_args)
                    __active_10267_stored_10481 = glam_release!(__active_10267_stored_10481, glam_args)
                    if __active_10267_to_sparse_10484[]
                        __active_10267_to_sparse_10484 = glam_release!(__active_10267_to_sparse_10484, glam_args)
                        __active_10267_alt_10467 = glam_release!(__active_10267_alt_10467, glam_args)
                        __active_10267_alt_10467 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_10267, 0), finch_size(_active_10267, 1), ))
                        (__D_new_new_10296_alt_10486, __D_new_new_10296_in_dense_10489, __active_10267_alt_10467, __active_10267_use_dense_10472, _D_new_new_10296, _D_prev_10266, _G_stored_10497, _G_stored_10510, _active_10267, D, G, ) = kernel_c6711bf4d9c94d1793b806dbd4280de4(_active_10267, __D_new_new_10296_alt_10486, __D_new_new_10296_in_dense_10489, __active_10267_use_dense_10472, _D_new_new_10296, _D_prev_10266, _G_stored_10497, _G_stored_10510, D, G, __active_10267_alt_10467, finch_size(_active_10267, 0), finch_size(_active_10267, 1))
                    else
                        __active_10267_to_sparse_10484 = glam_release!(__active_10267_to_sparse_10484, glam_args)
                    end
                else
                    __active_10267_alt_10467 = glam_release!(__active_10267_alt_10467, glam_args)
                    __active_10267_alt_10467 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_new_new_10296, 0), finch_size(_D_new_new_10296, 1), ))
                    (__D_new_new_10296_alt_10486, __D_new_new_10296_in_dense_10489, __active_10267_alt_10467, __active_10267_use_dense_10472, _D_new_new_10296, _D_prev_10266, _G_stored_10497, _G_stored_10510, _active_10267, D, G, ) = kernel_c4a4b44cd2814a5dacd920902b7c83e4(_D_new_new_10296, _D_prev_10266, D, __D_new_new_10296_alt_10486, __D_new_new_10296_in_dense_10489, __active_10267_use_dense_10472, _G_stored_10497, _G_stored_10510, _active_10267, G, __active_10267_alt_10467, finch_size(_D_new_new_10296, 0), finch_size(_D_new_new_10296, 1))
                end
            else
                (__D_new_new_10296_alt_10486, __D_new_new_10296_in_dense_10489, __active_10267_alt_10467, _D_new_new_10296, _D_prev_10266, _G_stored_10497, _G_stored_10510, _active_10267, D, G, ) = kernel_510fb2916512400cba29bf09bd75c86a(D, __D_new_new_10296_alt_10486, __D_new_new_10296_in_dense_10489, __active_10267_alt_10467, _D_new_new_10296, _D_prev_10266, _G_stored_10497, _G_stored_10510, _active_10267, G, finch_size(D, 0), finch_size(D, 1))
                __active_10267_size_10473 = glam_size(_active_10267, 0)
                __active_10267_size_10474 = glam_size(_active_10267, 1)
                _D_stored_10475 = glam_dimension_size(D, 0)
                _D_stored_10476 = glam_dimension_size(D, 1)
                __D_new_new_10296_stored_10477 = glam_dimension_size(__D_new_new_10296_alt_10486, 0)
                __D_new_new_10296_stored_10478 = glam_dimension_size(__D_new_new_10296_alt_10486, 1)
                __active_10267_est_10479 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __active_10267_use_dense_10472 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_new_new_10296_alt_10486, __D_new_new_10296_in_dense_10489, __active_10267_alt_10467, __active_10267_use_dense_10472, _D_new_new_10296, _D_prev_10266, _G_stored_10497, _G_stored_10510, _active_10267, D, G, ) = kernel_ee6652b5778e42a8ab03a5e7786716a8(_D_stored_10475, _D_stored_10476, __D_new_new_10296_stored_10477, __D_new_new_10296_stored_10478, __active_10267_size_10473, __active_10267_size_10474, __D_new_new_10296_alt_10486, __D_new_new_10296_in_dense_10489, __active_10267_alt_10467, _D_new_new_10296, _D_prev_10266, _G_stored_10497, _G_stored_10510, _active_10267, D, G, __active_10267_est_10479, __active_10267_use_dense_10472)
                __D_new_new_10296_stored_10477 = glam_release!(__D_new_new_10296_stored_10477, glam_args)
                __D_new_new_10296_stored_10478 = glam_release!(__D_new_new_10296_stored_10478, glam_args)
                __active_10267_est_10479 = glam_release!(__active_10267_est_10479, glam_args)
                __active_10267_size_10473 = glam_release!(__active_10267_size_10473, glam_args)
                __active_10267_size_10474 = glam_release!(__active_10267_size_10474, glam_args)
                _D_stored_10475 = glam_release!(_D_stored_10475, glam_args)
                _D_stored_10476 = glam_release!(_D_stored_10476, glam_args)
                if __active_10267_use_dense_10472[]
                    __active_10267_nnz_count_10471 = glam_release!(__active_10267_nnz_count_10471, glam_args)
                    _active_10267 = glam_release!(_active_10267, glam_args)
                    _active_10267 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__D_new_new_10296_alt_10486, 0), finch_size(__D_new_new_10296_alt_10486, 1), ))
                    __active_10267_nnz_count_10471 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    ___active_10267_nnz_count_10471_local_18060 = Finch.Scalar{0, Int64}(0)
                    (__D_new_new_10296_alt_10486, __D_new_new_10296_in_dense_10489, __active_10267_alt_10467, _D_new_new_10296, _D_prev_10266, _G_stored_10497, _G_stored_10510, _active_10267, D, G, __active_10267_nnz_count_10471, ) = kernel_20969fc551014b55a88d06f6b5665d5d(__D_new_new_10296_alt_10486, _D_prev_10266, D, __D_new_new_10296_in_dense_10489, __active_10267_alt_10467, _D_new_new_10296, _G_stored_10497, _G_stored_10510, G, _active_10267, __active_10267_nnz_count_10471, ___active_10267_nnz_count_10471_local_18060, finch_size(__D_new_new_10296_alt_10486, 0), finch_size(__D_new_new_10296_alt_10486, 1))
                    ___active_10267_nnz_count_10471_local_18060 = glam_release!(___active_10267_nnz_count_10471_local_18060, glam_args)
                    __active_10267_use_dense_10472 = glam_release!(__active_10267_use_dense_10472, glam_args)
                    __active_10267_stored_10480 = glam_nnz(_active_10267, __active_10267_nnz_count_10471, 0)
                    __active_10267_stored_10481 = glam_nnz(_active_10267, __active_10267_nnz_count_10471, 1)
                    __active_10267_size_10482 = glam_size(_active_10267, 0)
                    __active_10267_size_10483 = glam_size(_active_10267, 1)
                    __active_10267_use_dense_10472 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __active_10267_to_sparse_10484 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_new_new_10296_alt_10486, __D_new_new_10296_in_dense_10489, __active_10267_alt_10467, __active_10267_to_sparse_10484, __active_10267_use_dense_10472, _D_new_new_10296, _D_prev_10266, _G_stored_10497, _G_stored_10510, _active_10267, D, G, ) = kernel_b03c7fdad8494559a0c1034244a792a3(__active_10267_stored_10480, __active_10267_stored_10481, __active_10267_size_10482, __active_10267_size_10483, __D_new_new_10296_alt_10486, __D_new_new_10296_in_dense_10489, __active_10267_alt_10467, _D_new_new_10296, _D_prev_10266, _G_stored_10497, _G_stored_10510, _active_10267, D, G, __active_10267_use_dense_10472, __active_10267_to_sparse_10484)
                    __active_10267_size_10482 = glam_release!(__active_10267_size_10482, glam_args)
                    __active_10267_size_10483 = glam_release!(__active_10267_size_10483, glam_args)
                    __active_10267_stored_10480 = glam_release!(__active_10267_stored_10480, glam_args)
                    __active_10267_stored_10481 = glam_release!(__active_10267_stored_10481, glam_args)
                    if __active_10267_to_sparse_10484[]
                        __active_10267_to_sparse_10484 = glam_release!(__active_10267_to_sparse_10484, glam_args)
                        __active_10267_alt_10467 = glam_release!(__active_10267_alt_10467, glam_args)
                        __active_10267_alt_10467 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_10267, 0), finch_size(_active_10267, 1), ))
                        (__D_new_new_10296_alt_10486, __D_new_new_10296_in_dense_10489, __active_10267_alt_10467, __active_10267_use_dense_10472, _D_new_new_10296, _D_prev_10266, _G_stored_10497, _G_stored_10510, _active_10267, D, G, ) = kernel_c6711bf4d9c94d1793b806dbd4280de4(_active_10267, __D_new_new_10296_alt_10486, __D_new_new_10296_in_dense_10489, __active_10267_use_dense_10472, _D_new_new_10296, _D_prev_10266, _G_stored_10497, _G_stored_10510, D, G, __active_10267_alt_10467, finch_size(_active_10267, 0), finch_size(_active_10267, 1))
                    else
                        __active_10267_to_sparse_10484 = glam_release!(__active_10267_to_sparse_10484, glam_args)
                    end
                else
                    __active_10267_alt_10467 = glam_release!(__active_10267_alt_10467, glam_args)
                    __active_10267_alt_10467 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_new_new_10296_alt_10486, 0), finch_size(__D_new_new_10296_alt_10486, 1), ))
                    (__D_new_new_10296_alt_10486, __D_new_new_10296_in_dense_10489, __active_10267_alt_10467, __active_10267_use_dense_10472, _D_new_new_10296, _D_prev_10266, _G_stored_10497, _G_stored_10510, _active_10267, D, G, ) = kernel_b3ac7eaeab4e4cfe9d6a17a43f5c9f9e(__D_new_new_10296_alt_10486, _D_prev_10266, D, __D_new_new_10296_in_dense_10489, __active_10267_use_dense_10472, _D_new_new_10296, _G_stored_10497, _G_stored_10510, _active_10267, G, __active_10267_alt_10467, finch_size(__D_new_new_10296_alt_10486, 0), finch_size(__D_new_new_10296_alt_10486, 1))
                end
            end
            __active_10267_in_dense_10470 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__D_new_new_10296_alt_10486, __D_new_new_10296_in_dense_10489, __active_10267_alt_10467, __active_10267_in_dense_10470, __active_10267_use_dense_10472, _D_new_new_10296, _D_prev_10266, _G_stored_10497, _G_stored_10510, _active_10267, D, G, ) = kernel_25d324492d074411bf35c5780df21f0e(__active_10267_use_dense_10472, __D_new_new_10296_alt_10486, __D_new_new_10296_in_dense_10489, __active_10267_alt_10467, _D_new_new_10296, _D_prev_10266, _G_stored_10497, _G_stored_10510, _active_10267, D, G, __active_10267_in_dense_10470)
            if __active_10267_use_dense_10472[]
                __active_10267_use_dense_10472 = glam_release!(__active_10267_use_dense_10472, glam_args)
                _changed_10297 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __changed_10297_local_18227 = Finch.Scalar{false, Bool}(false)
                (__D_new_new_10296_alt_10486, __D_new_new_10296_in_dense_10489, __active_10267_alt_10467, __active_10267_in_dense_10470, _D_new_new_10296, _D_prev_10266, _G_stored_10497, _G_stored_10510, _active_10267, _changed_10297, D, G, ) = kernel_f5b55293f819477c99ccadaefd1d37c1(_active_10267, D, _D_prev_10266, __D_new_new_10296_alt_10486, __D_new_new_10296_in_dense_10489, __active_10267_alt_10467, __active_10267_in_dense_10470, _D_new_new_10296, _G_stored_10497, _G_stored_10510, G, _changed_10297, __changed_10297_local_18227, finch_size(_active_10267, 0), finch_size(_active_10267, 1))
                __changed_10297_local_18227 = glam_release!(__changed_10297_local_18227, glam_args)
            else
                __active_10267_use_dense_10472 = glam_release!(__active_10267_use_dense_10472, glam_args)
                _changed_10297 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __changed_10297_local_18272 = Finch.Scalar{false, Bool}(false)
                (__D_new_new_10296_alt_10486, __D_new_new_10296_in_dense_10489, __active_10267_alt_10467, __active_10267_in_dense_10470, _D_new_new_10296, _D_prev_10266, _G_stored_10497, _G_stored_10510, _active_10267, _changed_10297, D, G, ) = kernel_2f5789d7d97343e192027db9b7a8af11(__active_10267_alt_10467, D, _D_prev_10266, __D_new_new_10296_alt_10486, __D_new_new_10296_in_dense_10489, __active_10267_in_dense_10470, _D_new_new_10296, _G_stored_10497, _G_stored_10510, _active_10267, G, _changed_10297, __changed_10297_local_18272, finch_size(__active_10267_alt_10467, 0), finch_size(__active_10267_alt_10467, 1))
                __changed_10297_local_18272 = glam_release!(__changed_10297_local_18272, glam_args)
            end
        end
        _changed_10297 = glam_release!(_changed_10297, glam_args)
        __active_10267_in_alt_10485 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (__D_new_new_10296_in_dense_10489, __active_10267_in_alt_10485, D, ) = kernel_2abda2e4a57b4af688ad025231e4b6e5(__active_10267_in_dense_10470, __D_new_new_10296_in_dense_10489, D, __active_10267_in_alt_10485)
        __D_new_new_10296_alt_10486 = glam_release!(__D_new_new_10296_alt_10486, glam_args)
        __D_new_new_10296_nnz_count_10490 = glam_release!(__D_new_new_10296_nnz_count_10490, glam_args)
        __active_10267_alt_10467 = glam_release!(__active_10267_alt_10467, glam_args)
        __active_10267_in_dense_10470 = glam_release!(__active_10267_in_dense_10470, glam_args)
        __active_10267_nnz_count_10471 = glam_release!(__active_10267_nnz_count_10471, glam_args)
        _D_new_new_10296 = glam_release!(_D_new_new_10296, glam_args)
        _D_prev_10266 = glam_release!(_D_prev_10266, glam_args)
        _G_stored_10497 = glam_release!(_G_stored_10497, glam_args)
        _G_stored_10510 = glam_release!(_G_stored_10510, glam_args)
        _active_10267 = glam_release!(_active_10267, glam_args)
        if __active_10267_in_alt_10485[]
            __active_10267_in_alt_10485 = glam_release!(__active_10267_in_alt_10485, glam_args)
        else
            __active_10267_in_alt_10485 = glam_release!(__active_10267_in_alt_10485, glam_args)
        end
        __D_new_new_10296_in_alt_10517 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (__D_new_new_10296_in_alt_10517, D, ) = kernel_cff8081385a0416a892cd4371b90ab63(__D_new_new_10296_in_dense_10489, D, __D_new_new_10296_in_alt_10517)
        __D_new_new_10296_in_dense_10489 = glam_release!(__D_new_new_10296_in_dense_10489, glam_args)
        if __D_new_new_10296_in_alt_10517[]
            __D_new_new_10296_in_alt_10517 = glam_release!(__D_new_new_10296_in_alt_10517, glam_args)
        else
            __D_new_new_10296_in_alt_10517 = glam_release!(__D_new_new_10296_in_alt_10517, glam_args)
        end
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
