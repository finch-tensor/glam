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
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), source :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #ok#14148 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#14149 :: FiberTensorFType(ElementLevelFType(fv=False)), ##ok#14148_local#14297 :: LocalScalarFType(_fill_value=StaticFill(np.True_), _element_type=finch.bool)
# produces: #condition#14149, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(true, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Scalar{true, Bool}(true)
        v8 = 1
        v9 = 1
    Finch.@finch_kernel function kernel_b6daf1b2a56d4d05aea0872c20f0ee4e(v0,v1,v2,v3,v4,v5,v6,v8,v9)
        v0 .= Inf
        v0[identity(v1[] + 1)] <<Finch.initwrite(Inf)>>= 0.0
        v6 .= true
        for v11 = 1:v8
            for v12 = 1:v9
                v6[] &= (0 <= v2[v12,v11])
            end
        end
        v5 .= false
        v5[] <<Finch.initwrite(false)>>= v6[]
        return v5,v0,v3,v2
    end
end)

# block kernel 1
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#14120 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14121 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##start#14121_local#14312 :: LocalScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: #delta#14120, #start#14121, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v4 = Finch.Scalar{Inf, Float64}(Inf)
        v5 = 1
    Finch.@finch_kernel function kernel_2550b8a3ac8b4a749debca64c84ba33f(v0,v1,v2,v3,v4,v5)
        v2[] := 2.0
        v4 .= Inf
        for v8 = 1:v5
            v4[] <<min>>= v0[v8]
        end
        v3 .= Inf
        v3[] := v4[]
        return v2,v3,v0,v1
    end
end)

# block kernel 2
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#14120 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#14122 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #init_arg#14123 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#14121 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #ok#14130 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#14147 :: FiberTensorFType(ElementLevelFType(fv=False)), ##delta#14120_local#14360 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##ok#14130_local#14363 :: LocalScalarFType(_fill_value=StaticFill(np.True_), _element_type=finch.bool)
# produces: #D_bucket#14122, #condition#14147, #delta#14120, #init_arg#14123, #start#14121, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(true, Bool[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{true, Bool}(true)
        v10 = 1
        v11 = 1
    Finch.@finch_kernel function kernel_4981e3765e78437886902c49a5e41377(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v8 .= 0.0
        v8[] := v1[]
        v9 .= true
        for v14 = 1:v10
            for v15 = 1:v11
                let v16 = v0[v15,v14]
                    v9[] &= Finch.or(isequal(v16,Inf),!((v8[] <= v16)))
                end
            end
        end
        v7 .= false
        v7[] <<Finch.initwrite(false)>>= v9[]
        return v2,v7,v1,v3,v4,v5,v0
    end
end)

# block kernel 3
# arguments: #D_bucket#14122 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#14135 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #delta#14120 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14121 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#14131 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#14132 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#14137 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#14122, #D_reached#14135, #bucket#14131, #condition#14137, #delta#14120, #start#14121, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_8f2674e089984416a1f0b95fcaaae535(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v6[] := 0
        v7[] := 1
        v8 .= false
        v8[] <<Finch.initwrite(false)>>= (v7[] > 0)
        return v0,v1,v6,v8,v2,v3,v4,v5
    end
end)

# block kernel 4
# arguments: #start#14121 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#14131 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14120 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#14135_new#14158_alt#14185 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached#14135_new#14158 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14151_alt#14173 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#14193 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#14202 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#14133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14134 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#14151 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#14122_prev#14150 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #changed#14159 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#14151_in_dense#14175 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#14135_new#14158_in_dense#14187 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#14151_nnz_count#14176 :: FiberTensorFType(ElementLevelFType(fv=0)), ##lo#14133_local#14466 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#14134_local#14469 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ###active#14151_nnz_count#14176_local#14472 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ###D_reached#14135_new#14158_alt#14185, ###D_reached#14135_new#14158_in_dense#14187, ##D_bucket#14122_prev#14150, ##D_reached#14135_new#14158, ##active#14151_alt#14173, ##active#14151_in_dense#14175, #G_stored#14193, #G_stored#14202, #active#14151, #bucket#14131, #changed#14159, #delta#14120, #hi#14134, #lo#14133, #start#14121, D, G, ##active#14151_nnz_count#14176
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Scalar{0.0, Float64}(0.0)
        v19 = Finch.Scalar{0.0, Float64}(0.0)
        v20 = Finch.Scalar{0, Int64}(0)
        v21 = 1
    Finch.@finch_kernel function kernel_35652698741c4941a1e17be29cb64fda(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v18 .= 0.0
        v18[] := v10[]
        v19 .= 0.0
        v19[] := v11[]
        v18[] := (v0[] + (v1[] * v2[]))
        v19[] := (v0[] + ((v1[] + 1) * v2[]))
        v12 .= Inf
        v20 .= 0
        v13 .= Inf
        for v29 = 1:v21
            let v30 = v3[v29]
                v12[v29] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v30 >= v18[]),(v30 < v19[])),v30,Inf)
                v20[] += !isequal(ifelse(Finch.and((v30 >= v18[]),(v30 < v19[])),v30,Inf),Inf)
                v13[v29] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v30 >= v18[]),(v30 < v19[])),v30,Inf)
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
# arguments: ##active#14151_stored#14191 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#14192 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#14193 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#14135_new#14158_size#14190 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#14135_new#14158_alt#14185 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#14122_prev#14150 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#14135_new#14158 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14151_alt#14173 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#14202 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#14151 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#14131 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14120 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14134 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#14133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14121 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#14135_new#14158_est#14194 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#14135_new#14158_use_dense#14189 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#14135_new#14158_alt#14185, ###D_reached#14135_new#14158_use_dense#14189, ##D_bucket#14122_prev#14150, ##D_reached#14135_new#14158, ##active#14151_alt#14173, #G_stored#14193, #G_stored#14202, #active#14151, #bucket#14131, #delta#14120, #hi#14134, #lo#14133, #start#14121, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_b367fb329763447f8199c41e3725983c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17[] := min((max(min(v0[],v1[]),1) * max(v2[],1)),v3[])
        v18[] := (v17[] > (0.04 * v3[]))
        return v4,v18,v5,v6,v7,v2,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 6
# arguments: #active#14151 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#14135_new#14158_alt#14185 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#14122_prev#14150 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14151_alt#14173 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#14193 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#14202 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#14131 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14120 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14134 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#14133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14121 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#14135_new#14158 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#14135_new#14158_nnz_count#14188 :: FiberTensorFType(ElementLevelFType(fv=0)), ####D_reached#14135_new#14158_nnz_count#14188_local#14594 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ###D_reached#14135_new#14158_alt#14185, ##D_bucket#14122_prev#14150, ##D_reached#14135_new#14158, ##active#14151_alt#14173, #G_stored#14193, #G_stored#14202, #active#14151, #bucket#14131, #delta#14120, #hi#14134, #lo#14133, #start#14121, D, G, ###D_reached#14135_new#14158_nnz_count#14188
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_79ea4d9c30bd469492c2290e02b8ecb8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18)
        v13 .= Inf
        for v24 = 1:v16
            let v25 = v0[v24]
                if !isequal(v25,Inf)
                    for v26 = 1:v18
                        v13[v26] <<min>>= (v25 + v1[v26,v24])
                    end
                end
            end
        end
        v15 .= 0
        for v27 = 1:v18
            v15[] += !isequal(v13[v27],Inf)
        end
        v14 .= 0
        v14[] := v15[]
        return v2,v3,v13,v4,v5,v6,v0,v7,v8,v9,v10,v11,v12,v1,v14
    end
end)

# block kernel 7
# arguments: ###D_reached#14135_new#14158_stored#14195 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#14135_new#14158_size#14196 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#14135_new#14158_alt#14185 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#14122_prev#14150 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#14135_new#14158 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14151_alt#14173 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#14193 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#14202 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#14151 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#14131 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14120 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14134 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#14133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14121 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#14135_new#14158_use_dense#14189 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#14135_new#14158_to_sparse#14197 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#14135_new#14158_alt#14185, ###D_reached#14135_new#14158_to_sparse#14197, ###D_reached#14135_new#14158_use_dense#14189, ##D_bucket#14122_prev#14150, ##D_reached#14135_new#14158, ##active#14151_alt#14173, #G_stored#14193, #G_stored#14202, #active#14151, #bucket#14131, #delta#14120, #hi#14134, #lo#14133, #start#14121, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_1164d4f9e2fa4b35bc80f4ef8ec79c16(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16[] := (v0[] > (0.04 * v1[]))
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= !(v16[])
        return v2,v17,v16,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 8
# arguments: ##D_reached#14135_new#14158 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#14135_new#14158_use_dense#14189 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#14122_prev#14150 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14151_alt#14173 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#14193 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#14202 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#14151 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#14131 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14120 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14134 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#14133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14121 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#14135_new#14158_alt#14185 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###D_reached#14135_new#14158_alt#14185, ###D_reached#14135_new#14158_use_dense#14189, ##D_bucket#14122_prev#14150, ##D_reached#14135_new#14158, ##active#14151_alt#14173, #G_stored#14193, #G_stored#14202, #active#14151, #bucket#14131, #delta#14120, #hi#14134, #lo#14133, #start#14121, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = 1
    Finch.@finch_kernel function kernel_08148579a08a43019b1a4bf2741b43fa(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14 .= Inf
        for v23 = 1:v15
            let v24 = v0[v23]
                if !isequal(v24,Inf)
                    v14[v23] <<Finch.initwrite(Inf)>>= v24
                end
            end
        end
        return v14,v1,v2,v0,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 9
# arguments: #active#14151 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#14135_new#14158_use_dense#14189 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#14122_prev#14150 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#14135_new#14158 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14151_alt#14173 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#14193 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#14202 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#14131 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14120 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14134 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#14133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14121 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#14135_new#14158_alt#14185 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###D_reached#14135_new#14158_alt#14185, ###D_reached#14135_new#14158_use_dense#14189, ##D_bucket#14122_prev#14150, ##D_reached#14135_new#14158, ##active#14151_alt#14173, #G_stored#14193, #G_stored#14202, #active#14151, #bucket#14131, #delta#14120, #hi#14134, #lo#14133, #start#14121, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_5474a2ac1ea24489abdf10ec81085c91(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17)
        v14 .= Inf
        for v23 = 1:v15
            let v24 = v0[v23]
                if !isequal(v24,Inf)
                    for v25 = 1:v17
                        let v26 = v1[v25,v23]
                            if !isequal((v24 + v26),Inf)
                                v14[v25] <<min>>= (v24 + v26)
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
# arguments: ###D_reached#14135_new#14158_use_dense#14189 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#14135_new#14158_alt#14185 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#14122_prev#14150 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#14135_new#14158 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14151_alt#14173 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#14193 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#14202 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#14151 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#14131 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14120 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14134 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#14133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14121 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#14135_new#14158_in_dense#14187 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#14135_new#14158_alt#14185, ###D_reached#14135_new#14158_in_dense#14187, ##D_bucket#14122_prev#14150, ##D_reached#14135_new#14158, ##active#14151_alt#14173, #G_stored#14193, #G_stored#14202, #active#14151, #bucket#14131, #delta#14120, #hi#14134, #lo#14133, #start#14121, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_449fb5a555834051a3355f30d88a8e39(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= v0[]
        return v1,v15,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 11
# arguments: ###active#14151_alt#14173_stored#14200 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#14201 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#14202 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#14135_new#14158_size#14199 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#14135_new#14158_alt#14185 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#14122_prev#14150 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#14135_new#14158 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14151_alt#14173 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#14193 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#14151 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#14131 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14120 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14134 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#14133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14121 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#14135_new#14158_est#14203 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#14135_new#14158_use_dense#14198 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#14135_new#14158_alt#14185, ###D_reached#14135_new#14158_use_dense#14198, ##D_bucket#14122_prev#14150, ##D_reached#14135_new#14158, ##active#14151_alt#14173, #G_stored#14193, #G_stored#14202, #active#14151, #bucket#14131, #delta#14120, #hi#14134, #lo#14133, #start#14121, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_c75b08fc292b4f08b194fff2684af603(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17[] := min((max(min(v0[],v1[]),1) * max(v2[],1)),v3[])
        v18[] := (v17[] > (0.04 * v3[]))
        return v4,v18,v5,v6,v7,v8,v2,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 12
# arguments: ##active#14151_alt#14173 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#14135_new#14158_alt#14185 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#14122_prev#14150 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#14193 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#14202 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#14151 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#14131 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14120 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14134 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#14133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14121 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#14135_new#14158 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#14135_new#14158_nnz_count#14188 :: FiberTensorFType(ElementLevelFType(fv=0)), ####D_reached#14135_new#14158_nnz_count#14188_local#14847 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ###D_reached#14135_new#14158_alt#14185, ##D_bucket#14122_prev#14150, ##D_reached#14135_new#14158, ##active#14151_alt#14173, #G_stored#14193, #G_stored#14202, #active#14151, #bucket#14131, #delta#14120, #hi#14134, #lo#14133, #start#14121, D, G, ###D_reached#14135_new#14158_nnz_count#14188
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_40d00f713dba4112bf5780df66328de2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18)
        v13 .= Inf
        for v24 = 1:v16
            let v25 = v0[v24]
                if !isequal(v25,Inf)
                    for v26 = 1:v18
                        v13[v26] <<min>>= (v25 + v1[v26,v24])
                    end
                end
            end
        end
        v15 .= 0
        for v27 = 1:v18
            v15[] += !isequal(v13[v27],Inf)
        end
        v14 .= 0
        v14[] := v15[]
        return v2,v3,v13,v0,v4,v5,v6,v7,v8,v9,v10,v11,v12,v1,v14
    end
end)

# block kernel 13
# arguments: ###D_reached#14135_new#14158_stored#14204 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#14135_new#14158_size#14205 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#14135_new#14158_alt#14185 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#14122_prev#14150 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#14135_new#14158 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14151_alt#14173 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#14193 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#14202 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#14151 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#14131 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14120 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14134 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#14133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14121 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#14135_new#14158_use_dense#14198 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#14135_new#14158_to_sparse#14206 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#14135_new#14158_alt#14185, ###D_reached#14135_new#14158_to_sparse#14206, ###D_reached#14135_new#14158_use_dense#14198, ##D_bucket#14122_prev#14150, ##D_reached#14135_new#14158, ##active#14151_alt#14173, #G_stored#14193, #G_stored#14202, #active#14151, #bucket#14131, #delta#14120, #hi#14134, #lo#14133, #start#14121, D, G
# reuses kernel_1164d4f9e2fa4b35bc80f4ef8ec79c16

# block kernel 14
# arguments: ##D_reached#14135_new#14158 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#14135_new#14158_use_dense#14198 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#14122_prev#14150 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14151_alt#14173 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#14193 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#14202 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#14151 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#14131 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14120 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14134 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#14133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14121 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#14135_new#14158_alt#14185 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###D_reached#14135_new#14158_alt#14185, ###D_reached#14135_new#14158_use_dense#14198, ##D_bucket#14122_prev#14150, ##D_reached#14135_new#14158, ##active#14151_alt#14173, #G_stored#14193, #G_stored#14202, #active#14151, #bucket#14131, #delta#14120, #hi#14134, #lo#14133, #start#14121, D, G
# reuses kernel_08148579a08a43019b1a4bf2741b43fa

# block kernel 15
# arguments: ##active#14151_alt#14173 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#14135_new#14158_use_dense#14198 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#14122_prev#14150 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#14135_new#14158 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#14193 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#14202 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#14151 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#14131 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14120 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14134 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#14133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14121 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#14135_new#14158_alt#14185 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###D_reached#14135_new#14158_alt#14185, ###D_reached#14135_new#14158_use_dense#14198, ##D_bucket#14122_prev#14150, ##D_reached#14135_new#14158, ##active#14151_alt#14173, #G_stored#14193, #G_stored#14202, #active#14151, #bucket#14131, #delta#14120, #hi#14134, #lo#14133, #start#14121, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_5bcfa2d58a1c48a1a5e18490810e6876(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17)
        v14 .= Inf
        for v23 = 1:v15
            let v24 = v0[v23]
                if !isequal(v24,Inf)
                    for v25 = 1:v17
                        let v26 = v1[v25,v23]
                            if !isequal((v24 + v26),Inf)
                                v14[v25] <<min>>= (v24 + v26)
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
# arguments: ###D_reached#14135_new#14158_use_dense#14198 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#14135_new#14158_alt#14185 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#14122_prev#14150 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#14135_new#14158 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14151_alt#14173 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#14193 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#14202 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#14151 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#14131 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14120 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14134 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#14133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14121 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#14135_new#14158_in_dense#14187 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#14135_new#14158_alt#14185, ###D_reached#14135_new#14158_in_dense#14187, ##D_bucket#14122_prev#14150, ##D_reached#14135_new#14158, ##active#14151_alt#14173, #G_stored#14193, #G_stored#14202, #active#14151, #bucket#14131, #delta#14120, #hi#14134, #lo#14133, #start#14121, D, G
# reuses kernel_449fb5a555834051a3355f30d88a8e39

# block kernel 17
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#14135_new#14158 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#14135_new#14158_alt#14185 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#14135_new#14158_in_dense#14187 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#14122_prev#14150 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14151_alt#14173 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#14193 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#14202 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#14151 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#14131 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14120 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14134 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#14133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14121 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#14135_new#14158_alt#14185, ###D_reached#14135_new#14158_in_dense#14187, ##D_bucket#14122_prev#14150, ##D_reached#14135_new#14158, ##active#14151_alt#14173, #G_stored#14193, #G_stored#14202, #active#14151, #bucket#14131, #delta#14120, #hi#14134, #lo#14133, #start#14121, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = 1
    Finch.@finch_kernel function kernel_c95b69f175a248ca8e0c9a1cf0e3518e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        for v23 = 1:v15
            v0[v23] <<min>>= v1[v23]
        end
        return v2,v3,v4,v1,v5,v6,v7,v8,v9,v10,v11,v12,v13,v0,v14
    end
end)

# block kernel 18
# arguments: ###D_reached#14135_new#14158_stored#14179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#14151_size#14178 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#14135_new#14158_alt#14185 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#14135_new#14158_in_dense#14187 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#14122_prev#14150 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#14135_new#14158 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14151_alt#14173 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#14193 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#14202 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#14151 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#14131 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14120 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14134 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#14133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14121 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#14151_est#14180 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#14151_use_dense#14177 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#14135_new#14158_alt#14185, ###D_reached#14135_new#14158_in_dense#14187, ##D_bucket#14122_prev#14150, ##D_reached#14135_new#14158, ##active#14151_alt#14173, ##active#14151_use_dense#14177, #G_stored#14193, #G_stored#14202, #active#14151, #bucket#14131, #delta#14120, #hi#14134, #lo#14133, #start#14121, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_1fae0854447c4beb90aae0e133939b68(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17[] := min(v0[],v1[])
        v18[] := (v17[] > (0.04 * v1[]))
        return v2,v3,v4,v5,v6,v18,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 19
# arguments: ##D_reached#14135_new#14158 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#14122_prev#14150 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#14133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14134 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#14135_new#14158_alt#14185 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#14135_new#14158_in_dense#14187 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#14151_alt#14173 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#14193 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#14202 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#14131 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14120 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14121 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#14151 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14151_nnz_count#14176 :: FiberTensorFType(ElementLevelFType(fv=0)), ##lo#14133_local#15220 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#14134_local#15223 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ###active#14151_nnz_count#14176_local#15226 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ###D_reached#14135_new#14158_alt#14185, ###D_reached#14135_new#14158_in_dense#14187, ##D_bucket#14122_prev#14150, ##D_reached#14135_new#14158, ##active#14151_alt#14173, #G_stored#14193, #G_stored#14202, #active#14151, #bucket#14131, #delta#14120, #hi#14134, #lo#14133, #start#14121, D, G, ##active#14151_nnz_count#14176
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Scalar{0.0, Float64}(0.0)
        v17 = Finch.Scalar{0.0, Float64}(0.0)
        v18 = Finch.Scalar{0, Int64}(0)
        v19 = 1
    Finch.@finch_kernel function kernel_62e2122078734a2fb7466b79ae43f5d2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v16 .= 0.0
        v16[] := v3[]
        v17 .= 0.0
        v17[] := v4[]
        v14 .= Inf
        v18 .= 0
        for v27 = 1:v19
            let v28 = v2[v27]
                let v29 = v1[v27]
                    let v30 = v0[v27]
                        v14[v27] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v30,Inf),!isequal(v29,ifelse(Finch.and((v28 >= v16[]),(v28 < v17[])),v28,Inf))),ifelse(Finch.and((v28 >= v16[]),(v28 < v17[])),v28,Inf),Inf)
                        v18[] += !isequal(ifelse(Finch.and(!isequal(v30,Inf),!isequal(v29,ifelse(Finch.and((v28 >= v16[]),(v28 < v17[])),v28,Inf))),ifelse(Finch.and((v28 >= v16[]),(v28 < v17[])),v28,Inf),Inf),Inf)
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
# arguments: ##active#14151_stored#14181 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#14151_size#14182 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#14135_new#14158_alt#14185 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#14135_new#14158_in_dense#14187 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#14122_prev#14150 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#14135_new#14158 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14151_alt#14173 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#14193 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#14202 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#14151 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#14131 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14120 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14134 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#14133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14121 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#14151_use_dense#14177 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#14151_to_sparse#14183 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#14135_new#14158_alt#14185, ###D_reached#14135_new#14158_in_dense#14187, ##D_bucket#14122_prev#14150, ##D_reached#14135_new#14158, ##active#14151_alt#14173, ##active#14151_to_sparse#14183, ##active#14151_use_dense#14177, #G_stored#14193, #G_stored#14202, #active#14151, #bucket#14131, #delta#14120, #hi#14134, #lo#14133, #start#14121, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_d64131dfa77d4470957d10f1751118a7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17[] := (v0[] > (0.04 * v1[]))
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= !(v17[])
        return v2,v3,v4,v5,v6,v18,v17,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 21
# arguments: #active#14151 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#14135_new#14158_alt#14185 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#14135_new#14158_in_dense#14187 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#14122_prev#14150 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#14135_new#14158 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14151_use_dense#14177 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#14193 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#14202 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#14131 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14120 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14134 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#14133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14121 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#14151_alt#14173 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###D_reached#14135_new#14158_alt#14185, ###D_reached#14135_new#14158_in_dense#14187, ##D_bucket#14122_prev#14150, ##D_reached#14135_new#14158, ##active#14151_alt#14173, ##active#14151_use_dense#14177, #G_stored#14193, #G_stored#14202, #active#14151, #bucket#14131, #delta#14120, #hi#14134, #lo#14133, #start#14121, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = 1
    Finch.@finch_kernel function kernel_d958fe0ce859497e9d45f78f3952048b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15 .= Inf
        for v24 = 1:v16
            let v25 = v0[v24]
                if !isequal(v25,Inf)
                    v15[v24] <<Finch.initwrite(Inf)>>= v25
                end
            end
        end
        return v1,v2,v3,v4,v15,v5,v6,v7,v0,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 22
# arguments: ##D_reached#14135_new#14158 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#14122_prev#14150 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#14133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14134 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#14135_new#14158_alt#14185 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#14135_new#14158_in_dense#14187 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#14151_use_dense#14177 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#14193 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#14202 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#14151 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#14131 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14120 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14121 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#14151_alt#14173 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##lo#14133_local#15270 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#14134_local#15273 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ###D_reached#14135_new#14158_alt#14185, ###D_reached#14135_new#14158_in_dense#14187, ##D_bucket#14122_prev#14150, ##D_reached#14135_new#14158, ##active#14151_alt#14173, ##active#14151_use_dense#14177, #G_stored#14193, #G_stored#14202, #active#14151, #bucket#14131, #delta#14120, #hi#14134, #lo#14133, #start#14121, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = Finch.Scalar{0.0, Float64}(0.0)
        v17 = Finch.Scalar{0.0, Float64}(0.0)
        v18 = 1
    Finch.@finch_kernel function kernel_0c93db9ea3214b3881da20e3ceb499d1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v16 .= 0.0
        v16[] := v3[]
        v17 .= 0.0
        v17[] := v4[]
        v15 .= Inf
        for v26 = 1:v18
            let v27 = v2[v26]
                let v28 = v1[v26]
                    let v29 = v0[v26]
                        if !isequal(ifelse(Finch.and(!isequal(v29,Inf),!isequal(v28,ifelse(Finch.and((v27 >= v16[]),(v27 < v17[])),v27,Inf))),ifelse(Finch.and((v27 >= v16[]),(v27 < v17[])),v27,Inf),Inf),Inf)
                            v15[v26] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v29,Inf),!isequal(v28,ifelse(Finch.and((v27 >= v16[]),(v27 < v17[])),v27,Inf))),ifelse(Finch.and((v27 >= v16[]),(v27 < v17[])),v27,Inf),Inf)
                        end
                    end
                end
            end
        end
        return v5,v6,v1,v0,v15,v7,v8,v9,v10,v11,v12,v4,v3,v13,v2,v14
    end
end)

# block kernel 23
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#14135_new#14158_alt#14185 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#14135_new#14158_in_dense#14187 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#14122_prev#14150 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#14135_new#14158 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14151_alt#14173 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#14193 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#14202 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#14151 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#14131 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14120 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14134 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#14133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14121 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#14135_new#14158_alt#14185, ###D_reached#14135_new#14158_in_dense#14187, ##D_bucket#14122_prev#14150, ##D_reached#14135_new#14158, ##active#14151_alt#14173, #G_stored#14193, #G_stored#14202, #active#14151, #bucket#14131, #delta#14120, #hi#14134, #lo#14133, #start#14121, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = 1
    Finch.@finch_kernel function kernel_9c7a16087a5947378f44f64199e3846a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        for v23 = 1:v15
            v0[v23] <<min>>= v1[v23]
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v0,v14
    end
end)

# block kernel 24
# arguments: ###D_reached#14135_new#14158_stored#14179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#14151_size#14178 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#14135_new#14158_alt#14185 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#14135_new#14158_in_dense#14187 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#14122_prev#14150 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#14135_new#14158 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14151_alt#14173 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#14193 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#14202 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#14151 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#14131 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14120 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14134 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#14133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14121 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#14151_est#14180 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#14151_use_dense#14177 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#14135_new#14158_alt#14185, ###D_reached#14135_new#14158_in_dense#14187, ##D_bucket#14122_prev#14150, ##D_reached#14135_new#14158, ##active#14151_alt#14173, ##active#14151_use_dense#14177, #G_stored#14193, #G_stored#14202, #active#14151, #bucket#14131, #delta#14120, #hi#14134, #lo#14133, #start#14121, D, G
# reuses kernel_1fae0854447c4beb90aae0e133939b68

# block kernel 25
# arguments: ###D_reached#14135_new#14158_alt#14185 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#14122_prev#14150 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#14133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14134 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#14135_new#14158_in_dense#14187 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#14135_new#14158 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14151_alt#14173 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#14193 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#14202 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#14131 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14120 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14121 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#14151 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14151_nnz_count#14176 :: FiberTensorFType(ElementLevelFType(fv=0)), ##lo#14133_local#15450 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#14134_local#15453 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ###active#14151_nnz_count#14176_local#15456 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ###D_reached#14135_new#14158_alt#14185, ###D_reached#14135_new#14158_in_dense#14187, ##D_bucket#14122_prev#14150, ##D_reached#14135_new#14158, ##active#14151_alt#14173, #G_stored#14193, #G_stored#14202, #active#14151, #bucket#14131, #delta#14120, #hi#14134, #lo#14133, #start#14121, D, G, ##active#14151_nnz_count#14176
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Scalar{0.0, Float64}(0.0)
        v17 = Finch.Scalar{0.0, Float64}(0.0)
        v18 = Finch.Scalar{0, Int64}(0)
        v19 = 1
    Finch.@finch_kernel function kernel_390436a0528643ad9d0e18c7096fc41e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v16 .= 0.0
        v16[] := v3[]
        v17 .= 0.0
        v17[] := v4[]
        v14 .= Inf
        v18 .= 0
        for v27 = 1:v19
            let v28 = v2[v27]
                let v29 = v1[v27]
                    let v30 = v0[v27]
                        v14[v27] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v30,Inf),!isequal(v29,ifelse(Finch.and((v28 >= v16[]),(v28 < v17[])),v28,Inf))),ifelse(Finch.and((v28 >= v16[]),(v28 < v17[])),v28,Inf),Inf)
                        v18[] += !isequal(ifelse(Finch.and(!isequal(v30,Inf),!isequal(v29,ifelse(Finch.and((v28 >= v16[]),(v28 < v17[])),v28,Inf))),ifelse(Finch.and((v28 >= v16[]),(v28 < v17[])),v28,Inf),Inf),Inf)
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
# arguments: ##active#14151_stored#14181 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#14151_size#14182 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#14135_new#14158_alt#14185 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#14135_new#14158_in_dense#14187 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#14122_prev#14150 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#14135_new#14158 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14151_alt#14173 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#14193 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#14202 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#14151 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#14131 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14120 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14134 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#14133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14121 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#14151_use_dense#14177 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#14151_to_sparse#14183 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#14135_new#14158_alt#14185, ###D_reached#14135_new#14158_in_dense#14187, ##D_bucket#14122_prev#14150, ##D_reached#14135_new#14158, ##active#14151_alt#14173, ##active#14151_to_sparse#14183, ##active#14151_use_dense#14177, #G_stored#14193, #G_stored#14202, #active#14151, #bucket#14131, #delta#14120, #hi#14134, #lo#14133, #start#14121, D, G
# reuses kernel_d64131dfa77d4470957d10f1751118a7

# block kernel 27
# arguments: #active#14151 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#14135_new#14158_alt#14185 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#14135_new#14158_in_dense#14187 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#14122_prev#14150 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#14135_new#14158 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14151_use_dense#14177 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#14193 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#14202 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#14131 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14120 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14134 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#14133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14121 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#14151_alt#14173 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###D_reached#14135_new#14158_alt#14185, ###D_reached#14135_new#14158_in_dense#14187, ##D_bucket#14122_prev#14150, ##D_reached#14135_new#14158, ##active#14151_alt#14173, ##active#14151_use_dense#14177, #G_stored#14193, #G_stored#14202, #active#14151, #bucket#14131, #delta#14120, #hi#14134, #lo#14133, #start#14121, D, G
# reuses kernel_d958fe0ce859497e9d45f78f3952048b

# block kernel 28
# arguments: ###D_reached#14135_new#14158_alt#14185 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#14122_prev#14150 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#14133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14134 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#14135_new#14158_in_dense#14187 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#14135_new#14158 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14151_use_dense#14177 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#14193 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#14202 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#14151 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#14131 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14120 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14121 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#14151_alt#14173 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##lo#14133_local#15500 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#14134_local#15503 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ###D_reached#14135_new#14158_alt#14185, ###D_reached#14135_new#14158_in_dense#14187, ##D_bucket#14122_prev#14150, ##D_reached#14135_new#14158, ##active#14151_alt#14173, ##active#14151_use_dense#14177, #G_stored#14193, #G_stored#14202, #active#14151, #bucket#14131, #delta#14120, #hi#14134, #lo#14133, #start#14121, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = Finch.Scalar{0.0, Float64}(0.0)
        v17 = Finch.Scalar{0.0, Float64}(0.0)
        v18 = 1
    Finch.@finch_kernel function kernel_abc533a1a5fb42ccbe0437dabe294cc5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v16 .= 0.0
        v16[] := v3[]
        v17 .= 0.0
        v17[] := v4[]
        v15 .= Inf
        for v26 = 1:v18
            let v27 = v2[v26]
                let v28 = v1[v26]
                    let v29 = v0[v26]
                        if !isequal(ifelse(Finch.and(!isequal(v29,Inf),!isequal(v28,ifelse(Finch.and((v27 >= v16[]),(v27 < v17[])),v27,Inf))),ifelse(Finch.and((v27 >= v16[]),(v27 < v17[])),v27,Inf),Inf),Inf)
                            v15[v26] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v29,Inf),!isequal(v28,ifelse(Finch.and((v27 >= v16[]),(v27 < v17[])),v27,Inf))),ifelse(Finch.and((v27 >= v16[]),(v27 < v17[])),v27,Inf),Inf)
                        end
                    end
                end
            end
        end
        return v0,v5,v1,v6,v15,v7,v8,v9,v10,v11,v12,v4,v3,v13,v2,v14
    end
end)

# block kernel 29
# arguments: ##active#14151_use_dense#14177 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#14135_new#14158_alt#14185 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#14135_new#14158_in_dense#14187 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#14122_prev#14150 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#14135_new#14158 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14151_alt#14173 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#14193 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#14202 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#14151 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#14131 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14120 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14134 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#14133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14121 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#14151_in_dense#14175 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#14135_new#14158_alt#14185, ###D_reached#14135_new#14158_in_dense#14187, ##D_bucket#14122_prev#14150, ##D_reached#14135_new#14158, ##active#14151_alt#14173, ##active#14151_in_dense#14175, ##active#14151_use_dense#14177, #G_stored#14193, #G_stored#14202, #active#14151, #bucket#14131, #delta#14120, #hi#14134, #lo#14133, #start#14121, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_890729c0f6474d219e8220e1d95fc015(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v16,v0,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 30
# arguments: #active#14151 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#14133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14134 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#14122_prev#14150 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#14135_new#14158_alt#14185 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#14135_new#14158_in_dense#14187 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#14135_new#14158 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14151_alt#14173 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#14151_in_dense#14175 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#14193 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#14202 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#14131 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14120 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14121 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#14159 :: FiberTensorFType(ElementLevelFType(fv=False)), ##lo#14133_local#15637 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#14134_local#15640 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##changed#14159_local#15643 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ###D_reached#14135_new#14158_alt#14185, ###D_reached#14135_new#14158_in_dense#14187, ##D_bucket#14122_prev#14150, ##D_reached#14135_new#14158, ##active#14151_alt#14173, ##active#14151_in_dense#14175, #G_stored#14193, #G_stored#14202, #active#14151, #bucket#14131, #changed#14159, #delta#14120, #hi#14134, #lo#14133, #start#14121, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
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
    Finch.@finch_kernel function kernel_b03e650b4c63470f9d7544b80f259827(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v17 .= 0.0
        v17[] := v2[]
        v18 .= 0.0
        v18[] := v3[]
        v19 .= false
        for v28 = 1:v20
            let v29 = v1[v28]
                let v30 = v0[v28]
                    if !isequal(v30,Inf)
                        v4[v28] := ifelse(Finch.and((v29 >= v17[]),(v29 < v18[])),v29,Inf)
                    end
                    v19[] |= !isequal(v30,Inf)
                end
            end
        end
        v16 .= false
        v16[] := v19[]
        return v5,v6,v4,v7,v8,v9,v10,v11,v0,v12,v16,v13,v3,v2,v14,v1,v15
    end
end)

# block kernel 31
# arguments: ##active#14151_alt#14173 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#14133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14134 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#14122_prev#14150 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#14135_new#14158_alt#14185 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#14135_new#14158_in_dense#14187 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#14135_new#14158 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14151_in_dense#14175 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#14193 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#14202 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#14151 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#14131 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14120 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14121 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#14159 :: FiberTensorFType(ElementLevelFType(fv=False)), ##lo#14133_local#15690 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#14134_local#15693 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##changed#14159_local#15696 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ###D_reached#14135_new#14158_alt#14185, ###D_reached#14135_new#14158_in_dense#14187, ##D_bucket#14122_prev#14150, ##D_reached#14135_new#14158, ##active#14151_alt#14173, ##active#14151_in_dense#14175, #G_stored#14193, #G_stored#14202, #active#14151, #bucket#14131, #changed#14159, #delta#14120, #hi#14134, #lo#14133, #start#14121, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Scalar{0.0, Float64}(0.0)
        v18 = Finch.Scalar{0.0, Float64}(0.0)
        v19 = Finch.Scalar{false, Bool}(false)
        v20 = 1
    Finch.@finch_kernel function kernel_1922a0f035c64a669a2195471605d4d5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v17 .= 0.0
        v17[] := v2[]
        v18 .= 0.0
        v18[] := v3[]
        v19 .= false
        for v28 = 1:v20
            let v29 = v1[v28]
                let v30 = v0[v28]
                    if !isequal(v30,Inf)
                        v4[v28] := ifelse(Finch.and((v29 >= v17[]),(v29 < v18[])),v29,Inf)
                    end
                    v19[] |= !isequal(v30,Inf)
                end
            end
        end
        v16 .= false
        v16[] := v19[]
        return v5,v6,v4,v7,v0,v8,v9,v10,v11,v12,v16,v13,v3,v2,v14,v1,v15
    end
end)

# block kernel 32
# arguments: ##active#14151_in_dense#14175 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#14135_new#14158_alt#14185 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#14135_new#14158_in_dense#14187 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#14135_new#14158 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14151_alt#14173 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#14193 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#14202 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#14131 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14120 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14121 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#14151_in_alt#14184 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#14135_new#14158_alt#14185, ###D_reached#14135_new#14158_in_dense#14187, ##D_reached#14135_new#14158, ##active#14151_alt#14173, ##active#14151_in_alt#14184, #G_stored#14193, #G_stored#14202, #bucket#14131, #delta#14120, #start#14121, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_5033e81d32ae4a2fa9c3bbe9d4d12901(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v2,v3,v4,v12,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 33
# arguments: ###D_reached#14135_new#14158_in_dense#14187 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#14135_new#14158_alt#14185 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached#14135_new#14158 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14151_alt#14173 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#14193 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#14202 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#14131 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14120 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14121 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#14135_new#14158_in_alt#14207 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#14135_new#14158_alt#14185, ###D_reached#14135_new#14158_in_alt#14207, ##D_reached#14135_new#14158, ##active#14151_alt#14173, #G_stored#14193, #G_stored#14202, #bucket#14131, #delta#14120, #start#14121, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_2ab327736ef14f2488f0eb038c5b73fa(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v11,v2,v3,v4,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 34
# arguments: ###D_reached#14135_new#14158_alt#14185 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#14151_alt#14173 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#14193 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#14202 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#14131 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14120 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14121 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#14135_new#14158 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#14135_new#14158_nnz_count#14188 :: FiberTensorFType(ElementLevelFType(fv=0)), ####D_reached#14135_new#14158_nnz_count#14188_local#15758 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ###D_reached#14135_new#14158_alt#14185, ##D_reached#14135_new#14158, ##active#14151_alt#14173, #G_stored#14193, #G_stored#14202, #bucket#14131, #delta#14120, #start#14121, D, G, ###D_reached#14135_new#14158_nnz_count#14188
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = 1
    Finch.@finch_kernel function kernel_f4f66d8b2bea45d499aac921aceeb938(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v9 .= Inf
        v11 .= 0
        for v18 = 1:v12
            let v19 = v0[v18]
                v9[v18] <<Finch.initwrite(Inf)>>= v19
                v11[] += !isequal(v19,Inf)
            end
        end
        v10 .= 0
        v10[] := v11[]
        return v0,v9,v1,v2,v3,v4,v5,v6,v7,v8,v10
    end
end)

# block kernel 35
# arguments: #bucket#14131 :: FiberTensorFType(ElementLevelFType(fv=0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #start#14121 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#14120 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#14135_new#14158_alt#14185 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached#14135_new#14158 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14151_alt#14173 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#14193 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#14202 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #remaining#14132 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#14137 :: FiberTensorFType(ElementLevelFType(fv=False)), ##bucket#14131_local#15792 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64), ##start#14121_local#15795 :: LocalScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64), ##delta#14120_local#15798 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##remaining#14132_local#15801 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ###D_reached#14135_new#14158_alt#14185, ##D_reached#14135_new#14158, ##active#14151_alt#14173, #G_stored#14193, #G_stored#14202, #bucket#14131, #condition#14137, #delta#14120, #start#14121, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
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
    Finch.@finch_kernel function kernel_16e988aa316941d4a4e65fc5ccb5a563(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v12 .= 0
        v12[] := v0[]
        v13 .= Inf
        v13[] := v2[]
        v14 .= 0.0
        v14[] := v3[]
        v12[] += 1
        v15 .= 0
        for v22 = 1:v16
            let v23 = v1[v22]
                v15[] += Finch.and((v23 >= (v13[] + (v12[] * v14[]))),!isequal(v23,Inf))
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
# arguments: #delta#14120 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#14122 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #init_arg#14123 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#14121 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#14124 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#14127 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##delta#14120_local#14394 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: #D_bucket#14122, #G_H#14127, #G_L#14124, #delta#14120, #init_arg#14123, #start#14121, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = 1
        v10 = 1
    Finch.@finch_kernel function kernel_c744fbcebdf84c869bfd2771e91610df(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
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
        return v2,v7,v6,v0,v3,v4,v5
    end
end)

# block kernel 37
# arguments: #D_bucket#14122 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#14142 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#14127 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#14124 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#14120 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14121 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#14138 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#14139 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#14146 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#14122, #D_reached#14142, #G_H#14127, #G_L#14124, #bucket#14138, #condition#14146, #delta#14120, #start#14121, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_37c18bad745b44fb90787829854bfe0c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v7[] := 0
        v8[] := 1
        v9 .= false
        v9[] <<Finch.initwrite(false)>>= (v8[] > 0)
        return v0,v1,v2,v3,v7,v9,v4,v5,v6
    end
end)

# block kernel 38
# arguments: #start#14121 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#14138 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14120 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#14142_new#14163_alt#14220 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached#14142_new#14163 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#14124_stored#14228 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#14124_stored#14237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#14153_alt#14208 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#14127 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#14124 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#14140 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14141 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#14153 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#14122_prev#14152 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #changed#14164 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#14153_in_dense#14210 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#14142_new#14163_in_dense#14222 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#14153_nnz_count#14211 :: FiberTensorFType(ElementLevelFType(fv=0)), ##lo#14140_local#15881 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#14141_local#15884 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ###active#14153_nnz_count#14211_local#15887 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ###D_reached#14142_new#14163_alt#14220, ###D_reached#14142_new#14163_in_dense#14222, ##D_bucket#14122_prev#14152, ##D_reached#14142_new#14163, ##G_L#14124_stored#14228, ##G_L#14124_stored#14237, ##active#14153_alt#14208, ##active#14153_in_dense#14210, #G_H#14127, #G_L#14124, #active#14153, #bucket#14138, #changed#14164, #delta#14120, #hi#14141, #lo#14140, #start#14121, D, ##active#14153_nnz_count#14211
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Scalar{0.0, Float64}(0.0)
        v20 = Finch.Scalar{0.0, Float64}(0.0)
        v21 = Finch.Scalar{0, Int64}(0)
        v22 = 1
    Finch.@finch_kernel function kernel_1179767ff0e441fcb2daba347a6f86ba(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v19 .= 0.0
        v19[] := v11[]
        v20 .= 0.0
        v20[] := v12[]
        v19[] := (v0[] + (v1[] * v2[]))
        v20[] := (v0[] + ((v1[] + 1) * v2[]))
        v13 .= Inf
        v21 .= 0
        v14 .= Inf
        for v32 = 1:v22
            let v33 = v3[v32]
                v13[v32] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v33 >= v19[]),(v33 < v20[])),v33,Inf)
                v21[] += !isequal(ifelse(Finch.and((v33 >= v19[]),(v33 < v20[])),v33,Inf),Inf)
                v14[v32] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v33 >= v19[]),(v33 < v20[])),v33,Inf)
            end
        end
        v15[] := true
        v16[] := true
        v17[] := true
        v11 .= 0.0
        v11[] := v19[]
        v12 .= 0.0
        v12[] := v20[]
        v18 .= 0
        v18[] := v21[]
        return v4,v17,v14,v5,v6,v7,v8,v16,v9,v10,v13,v1,v15,v2,v12,v11,v0,v3,v18
    end
end)

# block kernel 39
# arguments: ##active#14153_stored#14226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#14124_size#14227 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_L#14124_stored#14228 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#14142_new#14163_size#14225 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#14142_new#14163_alt#14220 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#14122_prev#14152 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#14142_new#14163 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#14124_stored#14237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#14153_alt#14208 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#14127 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#14124 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#14153 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#14138 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14120 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14141 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#14140 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14121 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#14142_new#14163_est#14229 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#14142_new#14163_use_dense#14224 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#14142_new#14163_alt#14220, ###D_reached#14142_new#14163_use_dense#14224, ##D_bucket#14122_prev#14152, ##D_reached#14142_new#14163, ##G_L#14124_stored#14228, ##G_L#14124_stored#14237, ##active#14153_alt#14208, #G_H#14127, #G_L#14124, #active#14153, #bucket#14138, #delta#14120, #hi#14141, #lo#14140, #start#14121, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_cb6d441343ae4c54ab83b210fdab53ca(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v18[] := min((max(min(v0[],v1[]),1) * max(v2[],1)),v3[])
        v19[] := (v18[] > (0.04 * v3[]))
        return v4,v19,v5,v6,v2,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17
    end
end)

# block kernel 40
# arguments: #active#14153 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#14124 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#14142_new#14163_alt#14220 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#14122_prev#14152 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#14124_stored#14228 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#14124_stored#14237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#14153_alt#14208 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#14127 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#14138 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14120 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14141 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#14140 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14121 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#14142_new#14163 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#14142_new#14163_nnz_count#14223 :: FiberTensorFType(ElementLevelFType(fv=0)), ####D_reached#14142_new#14163_nnz_count#14223_local#16025 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ###D_reached#14142_new#14163_alt#14220, ##D_bucket#14122_prev#14152, ##D_reached#14142_new#14163, ##G_L#14124_stored#14228, ##G_L#14124_stored#14237, ##active#14153_alt#14208, #G_H#14127, #G_L#14124, #active#14153, #bucket#14138, #delta#14120, #hi#14141, #lo#14140, #start#14121, D, ###D_reached#14142_new#14163_nnz_count#14223
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Scalar{0, Int64}(0)
        v17 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_cc83eb0ee2cb423e9f63b1491f6deaf4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v19)
        v14 .= Inf
        for v27 = 1:v17
            let v28 = v0[v27]
                if !isequal(v28,Inf)
                    for v29 = 1:v19
                        v14[v29] <<min>>= (v28 + v1[v29,v27])
                    end
                end
            end
        end
        v16 .= 0
        for v30 = 1:v19
            v16[] += !isequal(v14[v30],Inf)
        end
        v15 .= 0
        v15[] := v16[]
        return v2,v3,v14,v4,v5,v6,v7,v1,v0,v8,v9,v10,v11,v12,v13,v15
    end
end)

# block kernel 41
# arguments: ###D_reached#14142_new#14163_stored#14230 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#14142_new#14163_size#14231 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#14142_new#14163_alt#14220 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#14122_prev#14152 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#14142_new#14163 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#14124_stored#14228 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#14124_stored#14237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#14153_alt#14208 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#14127 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#14124 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#14153 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#14138 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14120 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14141 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#14140 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14121 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#14142_new#14163_use_dense#14224 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#14142_new#14163_to_sparse#14232 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#14142_new#14163_alt#14220, ###D_reached#14142_new#14163_to_sparse#14232, ###D_reached#14142_new#14163_use_dense#14224, ##D_bucket#14122_prev#14152, ##D_reached#14142_new#14163, ##G_L#14124_stored#14228, ##G_L#14124_stored#14237, ##active#14153_alt#14208, #G_H#14127, #G_L#14124, #active#14153, #bucket#14138, #delta#14120, #hi#14141, #lo#14140, #start#14121, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_cb5d212171f244619e571a54884e21f7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17[] := (v0[] > (0.04 * v1[]))
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= !(v17[])
        return v2,v18,v17,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 42
# arguments: ##D_reached#14142_new#14163 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#14142_new#14163_use_dense#14224 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#14122_prev#14152 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#14124_stored#14228 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#14124_stored#14237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#14153_alt#14208 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#14127 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#14124 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#14153 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#14138 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14120 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14141 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#14140 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14121 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#14142_new#14163_alt#14220 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###D_reached#14142_new#14163_alt#14220, ###D_reached#14142_new#14163_use_dense#14224, ##D_bucket#14122_prev#14152, ##D_reached#14142_new#14163, ##G_L#14124_stored#14228, ##G_L#14124_stored#14237, ##active#14153_alt#14208, #G_H#14127, #G_L#14124, #active#14153, #bucket#14138, #delta#14120, #hi#14141, #lo#14140, #start#14121, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = 1
    Finch.@finch_kernel function kernel_47a88e02e056491893bb7f3dff9fbd48(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15 .= Inf
        for v26 = 1:v16
            let v27 = v0[v26]
                if !isequal(v27,Inf)
                    v15[v26] <<Finch.initwrite(Inf)>>= v27
                end
            end
        end
        return v15,v1,v2,v0,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 43
# arguments: #active#14153 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#14124 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#14142_new#14163_use_dense#14224 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#14122_prev#14152 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#14142_new#14163 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#14124_stored#14228 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#14124_stored#14237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#14153_alt#14208 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#14127 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#14138 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14120 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14141 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#14140 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14121 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#14142_new#14163_alt#14220 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###D_reached#14142_new#14163_alt#14220, ###D_reached#14142_new#14163_use_dense#14224, ##D_bucket#14122_prev#14152, ##D_reached#14142_new#14163, ##G_L#14124_stored#14228, ##G_L#14124_stored#14237, ##active#14153_alt#14208, #G_H#14127, #G_L#14124, #active#14153, #bucket#14138, #delta#14120, #hi#14141, #lo#14140, #start#14121, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_822e7de2f72145768487c4f2b86b5ab4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18)
        v15 .= Inf
        for v26 = 1:v16
            let v27 = v0[v26]
                if !isequal(v27,Inf)
                    for v28 = 1:v18
                        let v29 = v1[v28,v26]
                            if !isequal((v27 + v29),Inf)
                                v15[v28] <<min>>= (v27 + v29)
                            end
                        end
                    end
                end
            end
        end
        return v15,v2,v3,v4,v5,v6,v7,v8,v1,v0,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 44
# arguments: ###D_reached#14142_new#14163_use_dense#14224 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#14142_new#14163_alt#14220 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#14122_prev#14152 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#14142_new#14163 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#14124_stored#14228 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#14124_stored#14237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#14153_alt#14208 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#14127 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#14124 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#14153 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#14138 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14120 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14141 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#14140 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14121 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#14142_new#14163_in_dense#14222 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#14142_new#14163_alt#14220, ###D_reached#14142_new#14163_in_dense#14222, ##D_bucket#14122_prev#14152, ##D_reached#14142_new#14163, ##G_L#14124_stored#14228, ##G_L#14124_stored#14237, ##active#14153_alt#14208, #G_H#14127, #G_L#14124, #active#14153, #bucket#14138, #delta#14120, #hi#14141, #lo#14140, #start#14121, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_0696a149b8a442eaa55a51ad00c497d4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= v0[]
        return v1,v16,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 45
# arguments: ###active#14153_alt#14208_stored#14235 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#14124_size#14236 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_L#14124_stored#14237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#14142_new#14163_size#14234 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#14142_new#14163_alt#14220 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#14122_prev#14152 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#14142_new#14163 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#14124_stored#14228 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#14153_alt#14208 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#14127 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#14124 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#14153 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#14138 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14120 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14141 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#14140 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14121 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#14142_new#14163_est#14238 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#14142_new#14163_use_dense#14233 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#14142_new#14163_alt#14220, ###D_reached#14142_new#14163_use_dense#14233, ##D_bucket#14122_prev#14152, ##D_reached#14142_new#14163, ##G_L#14124_stored#14228, ##G_L#14124_stored#14237, ##active#14153_alt#14208, #G_H#14127, #G_L#14124, #active#14153, #bucket#14138, #delta#14120, #hi#14141, #lo#14140, #start#14121, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_f5d45a726cd640309000c9683dd82bed(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v18[] := min((max(min(v0[],v1[]),1) * max(v2[],1)),v3[])
        v19[] := (v18[] > (0.04 * v3[]))
        return v4,v19,v5,v6,v7,v2,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17
    end
end)

# block kernel 46
# arguments: ##active#14153_alt#14208 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_L#14124 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#14142_new#14163_alt#14220 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#14122_prev#14152 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#14124_stored#14228 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#14124_stored#14237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#14127 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#14153 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#14138 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14120 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14141 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#14140 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14121 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#14142_new#14163 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#14142_new#14163_nnz_count#14223 :: FiberTensorFType(ElementLevelFType(fv=0)), ####D_reached#14142_new#14163_nnz_count#14223_local#16302 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ###D_reached#14142_new#14163_alt#14220, ##D_bucket#14122_prev#14152, ##D_reached#14142_new#14163, ##G_L#14124_stored#14228, ##G_L#14124_stored#14237, ##active#14153_alt#14208, #G_H#14127, #G_L#14124, #active#14153, #bucket#14138, #delta#14120, #hi#14141, #lo#14140, #start#14121, D, ###D_reached#14142_new#14163_nnz_count#14223
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Scalar{0, Int64}(0)
        v17 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_871abe2638b04b45a0290466ed6304dc(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v19)
        v14 .= Inf
        for v27 = 1:v17
            let v28 = v0[v27]
                if !isequal(v28,Inf)
                    for v29 = 1:v19
                        v14[v29] <<min>>= (v28 + v1[v29,v27])
                    end
                end
            end
        end
        v16 .= 0
        for v30 = 1:v19
            v16[] += !isequal(v14[v30],Inf)
        end
        v15 .= 0
        v15[] := v16[]
        return v2,v3,v14,v4,v5,v0,v6,v1,v7,v8,v9,v10,v11,v12,v13,v15
    end
end)

# block kernel 47
# arguments: ###D_reached#14142_new#14163_stored#14239 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#14142_new#14163_size#14240 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#14142_new#14163_alt#14220 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#14122_prev#14152 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#14142_new#14163 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#14124_stored#14228 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#14124_stored#14237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#14153_alt#14208 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#14127 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#14124 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#14153 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#14138 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14120 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14141 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#14140 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14121 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#14142_new#14163_use_dense#14233 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#14142_new#14163_to_sparse#14241 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#14142_new#14163_alt#14220, ###D_reached#14142_new#14163_to_sparse#14241, ###D_reached#14142_new#14163_use_dense#14233, ##D_bucket#14122_prev#14152, ##D_reached#14142_new#14163, ##G_L#14124_stored#14228, ##G_L#14124_stored#14237, ##active#14153_alt#14208, #G_H#14127, #G_L#14124, #active#14153, #bucket#14138, #delta#14120, #hi#14141, #lo#14140, #start#14121, D
# reuses kernel_cb5d212171f244619e571a54884e21f7

# block kernel 48
# arguments: ##D_reached#14142_new#14163 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#14142_new#14163_use_dense#14233 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#14122_prev#14152 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#14124_stored#14228 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#14124_stored#14237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#14153_alt#14208 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#14127 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#14124 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#14153 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#14138 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14120 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14141 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#14140 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14121 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#14142_new#14163_alt#14220 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###D_reached#14142_new#14163_alt#14220, ###D_reached#14142_new#14163_use_dense#14233, ##D_bucket#14122_prev#14152, ##D_reached#14142_new#14163, ##G_L#14124_stored#14228, ##G_L#14124_stored#14237, ##active#14153_alt#14208, #G_H#14127, #G_L#14124, #active#14153, #bucket#14138, #delta#14120, #hi#14141, #lo#14140, #start#14121, D
# reuses kernel_47a88e02e056491893bb7f3dff9fbd48

# block kernel 49
# arguments: ##active#14153_alt#14208 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_L#14124 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#14142_new#14163_use_dense#14233 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#14122_prev#14152 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#14142_new#14163 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#14124_stored#14228 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#14124_stored#14237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#14127 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#14153 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#14138 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14120 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14141 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#14140 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14121 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#14142_new#14163_alt#14220 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###D_reached#14142_new#14163_alt#14220, ###D_reached#14142_new#14163_use_dense#14233, ##D_bucket#14122_prev#14152, ##D_reached#14142_new#14163, ##G_L#14124_stored#14228, ##G_L#14124_stored#14237, ##active#14153_alt#14208, #G_H#14127, #G_L#14124, #active#14153, #bucket#14138, #delta#14120, #hi#14141, #lo#14140, #start#14121, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_12ceaccd929e4e84ac3343def7f9bcce(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18)
        v15 .= Inf
        for v26 = 1:v16
            let v27 = v0[v26]
                if !isequal(v27,Inf)
                    for v28 = 1:v18
                        let v29 = v1[v28,v26]
                            if !isequal((v27 + v29),Inf)
                                v15[v28] <<min>>= (v27 + v29)
                            end
                        end
                    end
                end
            end
        end
        return v15,v2,v3,v4,v5,v6,v0,v7,v1,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 50
# arguments: ###D_reached#14142_new#14163_use_dense#14233 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#14142_new#14163_alt#14220 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#14122_prev#14152 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#14142_new#14163 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#14124_stored#14228 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#14124_stored#14237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#14153_alt#14208 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#14127 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#14124 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#14153 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#14138 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14120 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14141 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#14140 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14121 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#14142_new#14163_in_dense#14222 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#14142_new#14163_alt#14220, ###D_reached#14142_new#14163_in_dense#14222, ##D_bucket#14122_prev#14152, ##D_reached#14142_new#14163, ##G_L#14124_stored#14228, ##G_L#14124_stored#14237, ##active#14153_alt#14208, #G_H#14127, #G_L#14124, #active#14153, #bucket#14138, #delta#14120, #hi#14141, #lo#14140, #start#14121, D
# reuses kernel_0696a149b8a442eaa55a51ad00c497d4

# block kernel 51
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#14142_new#14163 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#14142_new#14163_alt#14220 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#14142_new#14163_in_dense#14222 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#14122_prev#14152 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#14124_stored#14228 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#14124_stored#14237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#14153_alt#14208 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#14127 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#14124 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#14153 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#14138 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14120 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14141 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#14140 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14121 :: FiberTensorFType(ElementLevelFType(fv=inf))
# produces: ###D_reached#14142_new#14163_alt#14220, ###D_reached#14142_new#14163_in_dense#14222, ##D_bucket#14122_prev#14152, ##D_reached#14142_new#14163, ##G_L#14124_stored#14228, ##G_L#14124_stored#14237, ##active#14153_alt#14208, #G_H#14127, #G_L#14124, #active#14153, #bucket#14138, #delta#14120, #hi#14141, #lo#14140, #start#14121, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = 1
    Finch.@finch_kernel function kernel_c76dd6cb6ccd459e8ed7b5d97d3269ff(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        for v26 = 1:v16
            v0[v26] <<min>>= v1[v26]
        end
        return v2,v3,v4,v1,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v0
    end
end)

# block kernel 52
# arguments: ###D_reached#14142_new#14163_stored#14214 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#14153_size#14213 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#14142_new#14163_alt#14220 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#14142_new#14163_in_dense#14222 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#14122_prev#14152 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#14142_new#14163 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#14124_stored#14228 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#14124_stored#14237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#14153_alt#14208 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#14127 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#14124 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#14153 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#14138 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14120 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14141 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#14140 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14121 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14153_est#14215 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#14153_use_dense#14212 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#14142_new#14163_alt#14220, ###D_reached#14142_new#14163_in_dense#14222, ##D_bucket#14122_prev#14152, ##D_reached#14142_new#14163, ##G_L#14124_stored#14228, ##G_L#14124_stored#14237, ##active#14153_alt#14208, ##active#14153_use_dense#14212, #G_H#14127, #G_L#14124, #active#14153, #bucket#14138, #delta#14120, #hi#14141, #lo#14140, #start#14121, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_36066eb0c3f542d6810fee00b222b9e7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v18[] := min(v0[],v1[])
        v19[] := (v18[] > (0.04 * v1[]))
        return v2,v3,v4,v5,v6,v7,v8,v19,v9,v10,v11,v12,v13,v14,v15,v16,v17
    end
end)

# block kernel 53
# arguments: ##D_reached#14142_new#14163 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#14122_prev#14152 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#14140 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14141 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#14142_new#14163_alt#14220 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#14142_new#14163_in_dense#14222 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_L#14124_stored#14228 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#14124_stored#14237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#14153_alt#14208 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#14127 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#14124 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#14138 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14120 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14121 :: FiberTensorFType(ElementLevelFType(fv=inf)), #active#14153 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14153_nnz_count#14211 :: FiberTensorFType(ElementLevelFType(fv=0)), ##lo#14140_local#16711 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#14141_local#16714 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ###active#14153_nnz_count#14211_local#16717 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ###D_reached#14142_new#14163_alt#14220, ###D_reached#14142_new#14163_in_dense#14222, ##D_bucket#14122_prev#14152, ##D_reached#14142_new#14163, ##G_L#14124_stored#14228, ##G_L#14124_stored#14237, ##active#14153_alt#14208, #G_H#14127, #G_L#14124, #active#14153, #bucket#14138, #delta#14120, #hi#14141, #lo#14140, #start#14121, D, ##active#14153_nnz_count#14211
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Scalar{0.0, Float64}(0.0)
        v18 = Finch.Scalar{0.0, Float64}(0.0)
        v19 = Finch.Scalar{0, Int64}(0)
        v20 = 1
    Finch.@finch_kernel function kernel_54f7079b0acd4d2aabe1a7f47d2782b6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v17 .= 0.0
        v17[] := v3[]
        v18 .= 0.0
        v18[] := v4[]
        v15 .= Inf
        v19 .= 0
        for v30 = 1:v20
            let v31 = v2[v30]
                let v32 = v1[v30]
                    let v33 = v0[v30]
                        v15[v30] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v33,Inf),!isequal(v32,ifelse(Finch.and((v31 >= v17[]),(v31 < v18[])),v31,Inf))),ifelse(Finch.and((v31 >= v17[]),(v31 < v18[])),v31,Inf),Inf)
                        v19[] += !isequal(ifelse(Finch.and(!isequal(v33,Inf),!isequal(v32,ifelse(Finch.and((v31 >= v17[]),(v31 < v18[])),v31,Inf))),ifelse(Finch.and((v31 >= v17[]),(v31 < v18[])),v31,Inf),Inf),Inf)
                    end
                end
            end
        end
        v16 .= 0
        v16[] := v19[]
        return v5,v6,v1,v0,v7,v8,v9,v10,v11,v15,v12,v13,v4,v3,v14,v2,v16
    end
end)

# block kernel 54
# arguments: ##active#14153_stored#14216 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#14153_size#14217 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#14142_new#14163_alt#14220 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#14142_new#14163_in_dense#14222 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#14122_prev#14152 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#14142_new#14163 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#14124_stored#14228 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#14124_stored#14237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#14153_alt#14208 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#14127 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#14124 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#14153 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#14138 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14120 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14141 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#14140 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14121 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14153_use_dense#14212 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#14153_to_sparse#14218 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#14142_new#14163_alt#14220, ###D_reached#14142_new#14163_in_dense#14222, ##D_bucket#14122_prev#14152, ##D_reached#14142_new#14163, ##G_L#14124_stored#14228, ##G_L#14124_stored#14237, ##active#14153_alt#14208, ##active#14153_to_sparse#14218, ##active#14153_use_dense#14212, #G_H#14127, #G_L#14124, #active#14153, #bucket#14138, #delta#14120, #hi#14141, #lo#14140, #start#14121, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_952d5f7153184475982b1e5a430c308c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v18[] := (v0[] > (0.04 * v1[]))
        v19 .= false
        v19[] <<Finch.initwrite(false)>>= !(v18[])
        return v2,v3,v4,v5,v6,v7,v8,v19,v18,v9,v10,v11,v12,v13,v14,v15,v16,v17
    end
end)

# block kernel 55
# arguments: #active#14153 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#14142_new#14163_alt#14220 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#14142_new#14163_in_dense#14222 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#14122_prev#14152 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#14142_new#14163 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#14124_stored#14228 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#14124_stored#14237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#14153_use_dense#14212 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#14127 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#14124 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#14138 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14120 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14141 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#14140 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14121 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14153_alt#14208 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###D_reached#14142_new#14163_alt#14220, ###D_reached#14142_new#14163_in_dense#14222, ##D_bucket#14122_prev#14152, ##D_reached#14142_new#14163, ##G_L#14124_stored#14228, ##G_L#14124_stored#14237, ##active#14153_alt#14208, ##active#14153_use_dense#14212, #G_H#14127, #G_L#14124, #active#14153, #bucket#14138, #delta#14120, #hi#14141, #lo#14140, #start#14121, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = 1
    Finch.@finch_kernel function kernel_a78b6bb970f641f8ae5ed13fde511519(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16 .= Inf
        for v27 = 1:v17
            let v28 = v0[v27]
                if !isequal(v28,Inf)
                    v16[v27] <<Finch.initwrite(Inf)>>= v28
                end
            end
        end
        return v1,v2,v3,v4,v5,v6,v16,v7,v8,v9,v0,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 56
# arguments: ##D_reached#14142_new#14163 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#14122_prev#14152 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#14140 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14141 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#14142_new#14163_alt#14220 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#14142_new#14163_in_dense#14222 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_L#14124_stored#14228 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#14124_stored#14237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#14153_use_dense#14212 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#14127 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#14124 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#14153 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#14138 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14120 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14121 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##active#14153_alt#14208 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##lo#14140_local#16765 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#14141_local#16768 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ###D_reached#14142_new#14163_alt#14220, ###D_reached#14142_new#14163_in_dense#14222, ##D_bucket#14122_prev#14152, ##D_reached#14142_new#14163, ##G_L#14124_stored#14228, ##G_L#14124_stored#14237, ##active#14153_alt#14208, ##active#14153_use_dense#14212, #G_H#14127, #G_L#14124, #active#14153, #bucket#14138, #delta#14120, #hi#14141, #lo#14140, #start#14121, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Scalar{0.0, Float64}(0.0)
        v18 = Finch.Scalar{0.0, Float64}(0.0)
        v19 = 1
    Finch.@finch_kernel function kernel_15c2c7d66b3643689c6da97e52752857(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v17 .= 0.0
        v17[] := v3[]
        v18 .= 0.0
        v18[] := v4[]
        v16 .= Inf
        for v29 = 1:v19
            let v30 = v2[v29]
                let v31 = v1[v29]
                    let v32 = v0[v29]
                        if !isequal(ifelse(Finch.and(!isequal(v32,Inf),!isequal(v31,ifelse(Finch.and((v30 >= v17[]),(v30 < v18[])),v30,Inf))),ifelse(Finch.and((v30 >= v17[]),(v30 < v18[])),v30,Inf),Inf),Inf)
                            v16[v29] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v32,Inf),!isequal(v31,ifelse(Finch.and((v30 >= v17[]),(v30 < v18[])),v30,Inf))),ifelse(Finch.and((v30 >= v17[]),(v30 < v18[])),v30,Inf),Inf)
                        end
                    end
                end
            end
        end
        return v5,v6,v1,v0,v7,v8,v16,v9,v10,v11,v12,v13,v14,v4,v3,v15,v2
    end
end)

# block kernel 57
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#14142_new#14163_alt#14220 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#14142_new#14163_in_dense#14222 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#14122_prev#14152 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#14142_new#14163 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#14124_stored#14228 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#14124_stored#14237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#14153_alt#14208 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#14127 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#14124 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#14153 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#14138 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14120 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14141 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#14140 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14121 :: FiberTensorFType(ElementLevelFType(fv=inf))
# produces: ###D_reached#14142_new#14163_alt#14220, ###D_reached#14142_new#14163_in_dense#14222, ##D_bucket#14122_prev#14152, ##D_reached#14142_new#14163, ##G_L#14124_stored#14228, ##G_L#14124_stored#14237, ##active#14153_alt#14208, #G_H#14127, #G_L#14124, #active#14153, #bucket#14138, #delta#14120, #hi#14141, #lo#14140, #start#14121, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = 1
    Finch.@finch_kernel function kernel_c0cf71d0f69448cd9eb64bb4c0d6eca9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        for v26 = 1:v16
            v0[v26] <<min>>= v1[v26]
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v0
    end
end)

# block kernel 58
# arguments: ###D_reached#14142_new#14163_stored#14214 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#14153_size#14213 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#14142_new#14163_alt#14220 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#14142_new#14163_in_dense#14222 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#14122_prev#14152 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#14142_new#14163 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#14124_stored#14228 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#14124_stored#14237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#14153_alt#14208 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#14127 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#14124 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#14153 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#14138 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14120 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14141 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#14140 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14121 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14153_est#14215 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#14153_use_dense#14212 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#14142_new#14163_alt#14220, ###D_reached#14142_new#14163_in_dense#14222, ##D_bucket#14122_prev#14152, ##D_reached#14142_new#14163, ##G_L#14124_stored#14228, ##G_L#14124_stored#14237, ##active#14153_alt#14208, ##active#14153_use_dense#14212, #G_H#14127, #G_L#14124, #active#14153, #bucket#14138, #delta#14120, #hi#14141, #lo#14140, #start#14121, D
# reuses kernel_36066eb0c3f542d6810fee00b222b9e7

# block kernel 59
# arguments: ###D_reached#14142_new#14163_alt#14220 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#14122_prev#14152 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#14140 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14141 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#14142_new#14163_in_dense#14222 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#14142_new#14163 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#14124_stored#14228 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#14124_stored#14237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#14153_alt#14208 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#14127 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#14124 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#14138 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14120 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14121 :: FiberTensorFType(ElementLevelFType(fv=inf)), #active#14153 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14153_nnz_count#14211 :: FiberTensorFType(ElementLevelFType(fv=0)), ##lo#14140_local#16961 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#14141_local#16964 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ###active#14153_nnz_count#14211_local#16967 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ###D_reached#14142_new#14163_alt#14220, ###D_reached#14142_new#14163_in_dense#14222, ##D_bucket#14122_prev#14152, ##D_reached#14142_new#14163, ##G_L#14124_stored#14228, ##G_L#14124_stored#14237, ##active#14153_alt#14208, #G_H#14127, #G_L#14124, #active#14153, #bucket#14138, #delta#14120, #hi#14141, #lo#14140, #start#14121, D, ##active#14153_nnz_count#14211
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Scalar{0.0, Float64}(0.0)
        v18 = Finch.Scalar{0.0, Float64}(0.0)
        v19 = Finch.Scalar{0, Int64}(0)
        v20 = 1
    Finch.@finch_kernel function kernel_bdd2be44c0eb446b80fca537187001d6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v17 .= 0.0
        v17[] := v3[]
        v18 .= 0.0
        v18[] := v4[]
        v15 .= Inf
        v19 .= 0
        for v30 = 1:v20
            let v31 = v2[v30]
                let v32 = v1[v30]
                    let v33 = v0[v30]
                        v15[v30] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v33,Inf),!isequal(v32,ifelse(Finch.and((v31 >= v17[]),(v31 < v18[])),v31,Inf))),ifelse(Finch.and((v31 >= v17[]),(v31 < v18[])),v31,Inf),Inf)
                        v19[] += !isequal(ifelse(Finch.and(!isequal(v33,Inf),!isequal(v32,ifelse(Finch.and((v31 >= v17[]),(v31 < v18[])),v31,Inf))),ifelse(Finch.and((v31 >= v17[]),(v31 < v18[])),v31,Inf),Inf),Inf)
                    end
                end
            end
        end
        v16 .= 0
        v16[] := v19[]
        return v0,v5,v1,v6,v7,v8,v9,v10,v11,v15,v12,v13,v4,v3,v14,v2,v16
    end
end)

# block kernel 60
# arguments: ##active#14153_stored#14216 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#14153_size#14217 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#14142_new#14163_alt#14220 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#14142_new#14163_in_dense#14222 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#14122_prev#14152 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#14142_new#14163 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#14124_stored#14228 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#14124_stored#14237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#14153_alt#14208 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#14127 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#14124 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#14153 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#14138 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14120 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14141 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#14140 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14121 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14153_use_dense#14212 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#14153_to_sparse#14218 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#14142_new#14163_alt#14220, ###D_reached#14142_new#14163_in_dense#14222, ##D_bucket#14122_prev#14152, ##D_reached#14142_new#14163, ##G_L#14124_stored#14228, ##G_L#14124_stored#14237, ##active#14153_alt#14208, ##active#14153_to_sparse#14218, ##active#14153_use_dense#14212, #G_H#14127, #G_L#14124, #active#14153, #bucket#14138, #delta#14120, #hi#14141, #lo#14140, #start#14121, D
# reuses kernel_952d5f7153184475982b1e5a430c308c

# block kernel 61
# arguments: #active#14153 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#14142_new#14163_alt#14220 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#14142_new#14163_in_dense#14222 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#14122_prev#14152 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#14142_new#14163 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#14124_stored#14228 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#14124_stored#14237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#14153_use_dense#14212 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#14127 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#14124 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#14138 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14120 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14141 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#14140 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14121 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14153_alt#14208 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###D_reached#14142_new#14163_alt#14220, ###D_reached#14142_new#14163_in_dense#14222, ##D_bucket#14122_prev#14152, ##D_reached#14142_new#14163, ##G_L#14124_stored#14228, ##G_L#14124_stored#14237, ##active#14153_alt#14208, ##active#14153_use_dense#14212, #G_H#14127, #G_L#14124, #active#14153, #bucket#14138, #delta#14120, #hi#14141, #lo#14140, #start#14121, D
# reuses kernel_a78b6bb970f641f8ae5ed13fde511519

# block kernel 62
# arguments: ###D_reached#14142_new#14163_alt#14220 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#14122_prev#14152 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#14140 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14141 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#14142_new#14163_in_dense#14222 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#14142_new#14163 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#14124_stored#14228 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#14124_stored#14237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#14153_use_dense#14212 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#14127 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#14124 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#14153 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#14138 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14120 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14121 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##active#14153_alt#14208 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##lo#14140_local#17015 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#14141_local#17018 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ###D_reached#14142_new#14163_alt#14220, ###D_reached#14142_new#14163_in_dense#14222, ##D_bucket#14122_prev#14152, ##D_reached#14142_new#14163, ##G_L#14124_stored#14228, ##G_L#14124_stored#14237, ##active#14153_alt#14208, ##active#14153_use_dense#14212, #G_H#14127, #G_L#14124, #active#14153, #bucket#14138, #delta#14120, #hi#14141, #lo#14140, #start#14121, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Scalar{0.0, Float64}(0.0)
        v18 = Finch.Scalar{0.0, Float64}(0.0)
        v19 = 1
    Finch.@finch_kernel function kernel_25e30cdf66c444599891b4703df9b58e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v17 .= 0.0
        v17[] := v3[]
        v18 .= 0.0
        v18[] := v4[]
        v16 .= Inf
        for v29 = 1:v19
            let v30 = v2[v29]
                let v31 = v1[v29]
                    let v32 = v0[v29]
                        if !isequal(ifelse(Finch.and(!isequal(v32,Inf),!isequal(v31,ifelse(Finch.and((v30 >= v17[]),(v30 < v18[])),v30,Inf))),ifelse(Finch.and((v30 >= v17[]),(v30 < v18[])),v30,Inf),Inf),Inf)
                            v16[v29] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v32,Inf),!isequal(v31,ifelse(Finch.and((v30 >= v17[]),(v30 < v18[])),v30,Inf))),ifelse(Finch.and((v30 >= v17[]),(v30 < v18[])),v30,Inf),Inf)
                        end
                    end
                end
            end
        end
        return v0,v5,v1,v6,v7,v8,v16,v9,v10,v11,v12,v13,v14,v4,v3,v15,v2
    end
end)

# block kernel 63
# arguments: ##active#14153_use_dense#14212 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#14142_new#14163_alt#14220 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#14142_new#14163_in_dense#14222 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#14122_prev#14152 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#14142_new#14163 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#14124_stored#14228 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#14124_stored#14237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#14153_alt#14208 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#14127 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#14124 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#14153 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#14138 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14120 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14141 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#14140 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14121 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14153_in_dense#14210 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#14142_new#14163_alt#14220, ###D_reached#14142_new#14163_in_dense#14222, ##D_bucket#14122_prev#14152, ##D_reached#14142_new#14163, ##G_L#14124_stored#14228, ##G_L#14124_stored#14237, ##active#14153_alt#14208, ##active#14153_in_dense#14210, ##active#14153_use_dense#14212, #G_H#14127, #G_L#14124, #active#14153, #bucket#14138, #delta#14120, #hi#14141, #lo#14140, #start#14121, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_b53bc0e68a3d46f1961f8334761989c3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v17,v0,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 64
# arguments: #active#14153 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#14140 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14141 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#14122_prev#14152 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#14142_new#14163_alt#14220 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#14142_new#14163_in_dense#14222 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#14142_new#14163 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#14124_stored#14228 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#14124_stored#14237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#14153_alt#14208 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#14153_in_dense#14210 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#14127 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#14124 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#14138 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14120 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14121 :: FiberTensorFType(ElementLevelFType(fv=inf)), #changed#14164 :: FiberTensorFType(ElementLevelFType(fv=False)), ##lo#14140_local#17164 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#14141_local#17167 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##changed#14164_local#17170 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ###D_reached#14142_new#14163_alt#14220, ###D_reached#14142_new#14163_in_dense#14222, ##D_bucket#14122_prev#14152, ##D_reached#14142_new#14163, ##G_L#14124_stored#14228, ##G_L#14124_stored#14237, ##active#14153_alt#14208, ##active#14153_in_dense#14210, #G_H#14127, #G_L#14124, #active#14153, #bucket#14138, #changed#14164, #delta#14120, #hi#14141, #lo#14140, #start#14121, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Scalar{0.0, Float64}(0.0)
        v19 = Finch.Scalar{0.0, Float64}(0.0)
        v20 = Finch.Scalar{false, Bool}(false)
        v21 = 1
    Finch.@finch_kernel function kernel_9888b48f88fc4af6a3555a9e1b3a4d61(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v18 .= 0.0
        v18[] := v2[]
        v19 .= 0.0
        v19[] := v3[]
        v20 .= false
        for v31 = 1:v21
            let v32 = v1[v31]
                let v33 = v0[v31]
                    if !isequal(v33,Inf)
                        v4[v31] := ifelse(Finch.and((v32 >= v18[]),(v32 < v19[])),v32,Inf)
                    end
                    v20[] |= !isequal(v33,Inf)
                end
            end
        end
        v17 .= false
        v17[] := v20[]
        return v5,v6,v4,v7,v8,v9,v10,v11,v12,v13,v0,v14,v17,v15,v3,v2,v16,v1
    end
end)

# block kernel 65
# arguments: ##active#14153_alt#14208 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#14140 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14141 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#14122_prev#14152 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#14142_new#14163_alt#14220 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#14142_new#14163_in_dense#14222 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#14142_new#14163 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#14124_stored#14228 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#14124_stored#14237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#14153_in_dense#14210 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#14127 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#14124 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#14153 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#14138 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14120 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14121 :: FiberTensorFType(ElementLevelFType(fv=inf)), #changed#14164 :: FiberTensorFType(ElementLevelFType(fv=False)), ##lo#14140_local#17221 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#14141_local#17224 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##changed#14164_local#17227 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ###D_reached#14142_new#14163_alt#14220, ###D_reached#14142_new#14163_in_dense#14222, ##D_bucket#14122_prev#14152, ##D_reached#14142_new#14163, ##G_L#14124_stored#14228, ##G_L#14124_stored#14237, ##active#14153_alt#14208, ##active#14153_in_dense#14210, #G_H#14127, #G_L#14124, #active#14153, #bucket#14138, #changed#14164, #delta#14120, #hi#14141, #lo#14140, #start#14121, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Scalar{0.0, Float64}(0.0)
        v19 = Finch.Scalar{0.0, Float64}(0.0)
        v20 = Finch.Scalar{false, Bool}(false)
        v21 = 1
    Finch.@finch_kernel function kernel_2664ed2486c14702b1d7f79a5f723621(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v18 .= 0.0
        v18[] := v2[]
        v19 .= 0.0
        v19[] := v3[]
        v20 .= false
        for v31 = 1:v21
            let v32 = v1[v31]
                let v33 = v0[v31]
                    if !isequal(v33,Inf)
                        v4[v31] := ifelse(Finch.and((v32 >= v18[]),(v32 < v19[])),v32,Inf)
                    end
                    v20[] |= !isequal(v33,Inf)
                end
            end
        end
        v17 .= false
        v17[] := v20[]
        return v5,v6,v4,v7,v8,v9,v0,v10,v11,v12,v13,v14,v17,v15,v3,v2,v16,v1
    end
end)

# block kernel 66
# arguments: ##active#14153_in_dense#14210 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#14142_new#14163_alt#14220 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#14142_new#14163_in_dense#14222 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#14142_new#14163 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#14124_stored#14228 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#14124_stored#14237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#14153_alt#14208 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#14127 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#14124 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#14138 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14120 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14141 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#14140 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14121 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14153_in_alt#14219 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#14142_new#14163_alt#14220, ###D_reached#14142_new#14163_in_dense#14222, ##D_reached#14142_new#14163, ##G_L#14124_stored#14228, ##G_L#14124_stored#14237, ##active#14153_alt#14208, ##active#14153_in_alt#14219, #G_H#14127, #G_L#14124, #bucket#14138, #delta#14120, #hi#14141, #lo#14140, #start#14121, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_aeaa2a9dfd6c43edacc07baebc95b070(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v2,v3,v4,v5,v6,v15,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 67
# arguments: ###D_reached#14142_new#14163_in_dense#14222 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#14142_new#14163_alt#14220 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached#14142_new#14163 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#14124_stored#14228 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#14124_stored#14237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#14153_alt#14208 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#14127 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#14124 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#14138 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14120 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14141 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#14140 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14121 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#14142_new#14163_in_alt#14242 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#14142_new#14163_alt#14220, ###D_reached#14142_new#14163_in_alt#14242, ##D_reached#14142_new#14163, ##G_L#14124_stored#14228, ##G_L#14124_stored#14237, ##active#14153_alt#14208, #G_H#14127, #G_L#14124, #bucket#14138, #delta#14120, #hi#14141, #lo#14140, #start#14121, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_5bc92277dafa4b37ad1d52dab0dd4c90(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v14,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 68
# arguments: ###D_reached#14142_new#14163_alt#14220 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_L#14124_stored#14228 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#14124_stored#14237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#14153_alt#14208 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#14127 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#14124 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#14138 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14120 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14141 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#14140 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14121 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#14142_new#14163 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#14142_new#14163_nnz_count#14223 :: FiberTensorFType(ElementLevelFType(fv=0)), ####D_reached#14142_new#14163_nnz_count#14223_local#17305 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ###D_reached#14142_new#14163_alt#14220, ##D_reached#14142_new#14163, ##G_L#14124_stored#14228, ##G_L#14124_stored#14237, ##active#14153_alt#14208, #G_H#14127, #G_L#14124, #bucket#14138, #delta#14120, #hi#14141, #lo#14140, #start#14121, D, ###D_reached#14142_new#14163_nnz_count#14223
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = 1
    Finch.@finch_kernel function kernel_de455bf5664c4f2a87146df9f795c80f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v12 .= Inf
        v14 .= 0
        for v23 = 1:v15
            let v24 = v0[v23]
                v12[v23] <<Finch.initwrite(Inf)>>= v24
                v14[] += !isequal(v24,Inf)
            end
        end
        v13 .= 0
        v13[] := v14[]
        return v0,v12,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13
    end
end)

# block kernel 69
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#14140 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14141 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#14127 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#14138 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#14121 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#14120 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#14142_new#14163_alt#14220 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached#14142_new#14163 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#14124_stored#14228 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#14124_stored#14237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#14153_alt#14208 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_L#14124 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#14122 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached_heavy#14144 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #remaining#14139 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#14146 :: FiberTensorFType(ElementLevelFType(fv=False)), ##lo#14140_local#17357 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#14141_local#17360 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##bucket#14138_local#17363 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64), ##start#14121_local#17366 :: LocalScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64), ##delta#14120_local#17369 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##remaining#14139_local#17372 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ###D_reached#14142_new#14163_alt#14220, ##D_reached#14142_new#14163, ##G_L#14124_stored#14228, ##G_L#14124_stored#14237, ##active#14153_alt#14208, #G_H#14127, #G_L#14124, #bucket#14138, #condition#14146, #delta#14120, #start#14121, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Scalar{0.0, Float64}(0.0)
        v18 = Finch.Scalar{0.0, Float64}(0.0)
        v19 = Finch.Scalar{0, Int64}(0)
        v20 = Finch.Scalar{Inf, Float64}(Inf)
        v21 = Finch.Scalar{0.0, Float64}(0.0)
        v22 = Finch.Scalar{0, Int64}(0)
        v23 = 1
    Finch.@finch_kernel function kernel_27543944a7154230bf21b4a9c41c55c7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v17 .= 0.0
        v17[] := v1[]
        v18 .= 0.0
        v18[] := v2[]
        v19 .= 0
        v19[] := v4[]
        v20 .= Inf
        v20[] := v5[]
        v21 .= 0.0
        v21[] := v6[]
        v13 .= Inf
        for v33 = 1:v23
            let v34 = v0[v33]
                v13[v33] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v34 >= v17[]),(v34 < v18[])),v34,Inf)
            end
        end
        v14 .= Inf
        for v35 = 1:v23
            let v36 = v13[v35]
                if !isequal(v36,Inf)
                    for v37 = 1:v23
                        let v38 = v3[v37,v35]
                            if !isequal((v36 + v38),Inf)
                                v14[v37] <<min>>= (v36 + v38)
                            end
                        end
                    end
                end
            end
        end
        for v39 = 1:v23
            v0[v39] <<min>>= v14[v39]
        end
        v19[] += 1
        v22 .= 0
        for v40 = 1:v23
            let v41 = v0[v40]
                v22[] += Finch.and((v41 >= (v20[] + (v19[] * v21[]))),!isequal(v41,Inf))
            end
        end
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= (v22[] > 0)
        v4 .= 0
        v4[] := v19[]
        return v7,v8,v9,v10,v11,v3,v12,v4,v16,v6,v5,v0
    end
end)

# block kernel 70
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#14157 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#14156 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14157_nnz_count#14246 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#14157_nnz_count#14246_local#14335 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: #D_prev#14156, #active#14157, D, D_new, G, ##active#14157_nnz_count#14246
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Scalar{0, Int64}(0)
        v7 = 1
    Finch.@finch_kernel function kernel_d3af784a5be146ee9a1b4a0858ba1875(v0,v1,v2,v3,v4,v5,v6,v7)
        v3 .= Inf
        v6 .= 0
        v4 .= Inf
        for v13 = 1:v7
            let v14 = v0[v13]
                v3[v13] <<Finch.initwrite(Inf)>>= v14
                v6[] += !isequal(v14,Inf)
                v4[v13] <<Finch.initwrite(Inf)>>= v14
            end
        end
        v5 .= 0
        v5[] := v6[]
        return v4,v3,v0,v1,v2,v5
    end
end)

# block kernel 71
# arguments: #D_new_new#14168 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#14156 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#14157 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#14169 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_new_new#14168, #D_prev#14156, #active#14157, #changed#14169, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_04d81638bdf544af9e4c010da5025dc1(v0,v1,v2,v3,v4,v5)
        v5[] := true
        return v0,v1,v2,v5,v3,v4
    end
end)

# block kernel 72
# arguments: ##active#14157_alt#14243 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#14168 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#14156 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#14157 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #changed#14169 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#14157_in_dense#14245 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#14157_alt#14243, ##active#14157_in_dense#14245, #D_new_new#14168, #D_prev#14156, #active#14157, #changed#14169, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_d797cf6efab446cbbd322def5f5e400f(v0,v1,v2,v3,v4,v5,v6,v7)
        v7[] := true
        return v0,v7,v1,v2,v3,v4,v5,v6
    end
end)

# block kernel 73
# arguments: ##D_new_new#14168_alt#14256 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#14157_alt#14243 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#14157_in_dense#14245 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#14168 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#14156 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#14157 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #changed#14169 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#14168_in_dense#14258 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#14168_alt#14256, ##D_new_new#14168_in_dense#14258, ##active#14157_alt#14243, ##active#14157_in_dense#14245, #D_new_new#14168, #D_prev#14156, #active#14157, #changed#14169, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_1b4047a731764c1dbab7d5facca52c57(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v9[] := true
        return v0,v9,v1,v2,v3,v4,v5,v6,v7,v8
    end
end)

# block kernel 74
# arguments: ##active#14157_stored#14262 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#14263 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#14264 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#14168_size#14261 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#14168_alt#14256 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#14157_alt#14243 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#14168 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#14156 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#14273 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#14157 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#14168_est#14265 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#14168_use_dense#14260 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#14168_alt#14256, ##D_new_new#14168_use_dense#14260, ##active#14157_alt#14243, #D_new_new#14168, #D_prev#14156, #G_stored#14264, #G_stored#14273, #active#14157, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_d31b6fa9d67e4030bac9740dc641c98c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12[] := min((max(min(v0[],v1[]),1) * max(v2[],1)),v3[])
        v13[] := (v12[] > (0.04 * v3[]))
        return v4,v13,v5,v6,v7,v2,v8,v9,v10,v11
    end
end)

# block kernel 75
# arguments: #active#14157 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#14168_alt#14256 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#14157_alt#14243 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#14156 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#14264 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#14273 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_new_new#14168 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#14168_nnz_count#14259 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_new_new#14168_nnz_count#14259_local#17520 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##D_new_new#14168_alt#14256, ##active#14157_alt#14243, #D_new_new#14168, #D_prev#14156, #G_stored#14264, #G_stored#14273, #active#14157, D, G, ##D_new_new#14168_nnz_count#14259
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_6e3363be49f74b619cce7eea87b941fb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13)
        v8 .= Inf
        for v19 = 1:v11
            let v20 = v0[v19]
                if !isequal(v20,Inf)
                    for v21 = 1:v13
                        v8[v21] <<min>>= (v20 + v1[v21,v19])
                    end
                end
            end
        end
        v10 .= 0
        for v22 = 1:v13
            v10[] += !isequal(v8[v22],Inf)
        end
        v9 .= 0
        v9[] := v10[]
        return v2,v3,v8,v4,v5,v6,v0,v7,v1,v9
    end
end)

# block kernel 76
# arguments: ##D_new_new#14168_stored#14266 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#14168_size#14267 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#14168_alt#14256 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#14157_alt#14243 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#14168 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#14156 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#14264 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#14273 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#14157 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#14168_use_dense#14260 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#14168_to_sparse#14268 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#14168_alt#14256, ##D_new_new#14168_to_sparse#14268, ##D_new_new#14168_use_dense#14260, ##active#14157_alt#14243, #D_new_new#14168, #D_prev#14156, #G_stored#14264, #G_stored#14273, #active#14157, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_60ef4c4b6e9f4eb3a2202f4250f40957(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11[] := (v0[] > (0.04 * v1[]))
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= !(v11[])
        return v2,v12,v11,v3,v4,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 77
# arguments: #D_new_new#14168 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#14168_use_dense#14260 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#14157_alt#14243 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#14156 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#14264 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#14273 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#14157 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#14168_alt#14256 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_new_new#14168_alt#14256, ##D_new_new#14168_use_dense#14260, ##active#14157_alt#14243, #D_new_new#14168, #D_prev#14156, #G_stored#14264, #G_stored#14273, #active#14157, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = 1
    Finch.@finch_kernel function kernel_47fbca5259f94fa3b0dc23db69e663a8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v9 .= Inf
        for v18 = 1:v10
            let v19 = v0[v18]
                if !isequal(v19,Inf)
                    v9[v18] <<Finch.initwrite(Inf)>>= v19
                end
            end
        end
        return v9,v1,v2,v0,v3,v4,v5,v6,v7,v8
    end
end)

# block kernel 78
# arguments: #active#14157 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#14168_use_dense#14260 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#14157_alt#14243 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#14168 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#14156 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#14264 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#14273 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#14168_alt#14256 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_new_new#14168_alt#14256, ##D_new_new#14168_use_dense#14260, ##active#14157_alt#14243, #D_new_new#14168, #D_prev#14156, #G_stored#14264, #G_stored#14273, #active#14157, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_78c96383eb434ecdac52d97cb8aacb21(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v12)
        v9 .= Inf
        for v18 = 1:v10
            let v19 = v0[v18]
                if !isequal(v19,Inf)
                    for v20 = 1:v12
                        let v21 = v1[v20,v18]
                            if !isequal((v19 + v21),Inf)
                                v9[v20] <<min>>= (v19 + v21)
                            end
                        end
                    end
                end
            end
        end
        return v9,v2,v3,v4,v5,v6,v7,v0,v8,v1
    end
end)

# block kernel 79
# arguments: ##D_new_new#14168_use_dense#14260 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#14168_alt#14256 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#14157_alt#14243 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#14168 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#14156 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#14264 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#14273 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#14157 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#14168_in_dense#14258 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#14168_alt#14256, ##D_new_new#14168_in_dense#14258, ##active#14157_alt#14243, #D_new_new#14168, #D_prev#14156, #G_stored#14264, #G_stored#14273, #active#14157, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_96da373828a4499db4361c4ec5da5186(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10 .= false
        v10[] <<Finch.initwrite(false)>>= v0[]
        return v1,v10,v2,v3,v4,v5,v6,v7,v8,v9
    end
end)

# block kernel 80
# arguments: ###active#14157_alt#14243_stored#14271 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#14272 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#14273 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#14168_size#14270 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#14168_alt#14256 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#14157_alt#14243 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#14168 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#14156 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#14264 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#14157 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#14168_est#14274 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#14168_use_dense#14269 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#14168_alt#14256, ##D_new_new#14168_use_dense#14269, ##active#14157_alt#14243, #D_new_new#14168, #D_prev#14156, #G_stored#14264, #G_stored#14273, #active#14157, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_783fbfb2b762471e98cb837d92466237(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12[] := min((max(min(v0[],v1[]),1) * max(v2[],1)),v3[])
        v13[] := (v12[] > (0.04 * v3[]))
        return v4,v13,v5,v6,v7,v8,v2,v9,v10,v11
    end
end)

# block kernel 81
# arguments: ##active#14157_alt#14243 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#14168_alt#14256 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#14156 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#14264 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#14273 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#14157 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_new_new#14168 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#14168_nnz_count#14259 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_new_new#14168_nnz_count#14259_local#17713 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##D_new_new#14168_alt#14256, ##active#14157_alt#14243, #D_new_new#14168, #D_prev#14156, #G_stored#14264, #G_stored#14273, #active#14157, D, G, ##D_new_new#14168_nnz_count#14259
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_5d1c655514884ee2a9defae3bf818883(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13)
        v8 .= Inf
        for v19 = 1:v11
            let v20 = v0[v19]
                if !isequal(v20,Inf)
                    for v21 = 1:v13
                        v8[v21] <<min>>= (v20 + v1[v21,v19])
                    end
                end
            end
        end
        v10 .= 0
        for v22 = 1:v13
            v10[] += !isequal(v8[v22],Inf)
        end
        v9 .= 0
        v9[] := v10[]
        return v2,v0,v8,v3,v4,v5,v6,v7,v1,v9
    end
end)

# block kernel 82
# arguments: ##D_new_new#14168_stored#14275 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#14168_size#14276 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#14168_alt#14256 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#14157_alt#14243 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#14168 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#14156 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#14264 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#14273 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#14157 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#14168_use_dense#14269 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#14168_to_sparse#14277 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#14168_alt#14256, ##D_new_new#14168_to_sparse#14277, ##D_new_new#14168_use_dense#14269, ##active#14157_alt#14243, #D_new_new#14168, #D_prev#14156, #G_stored#14264, #G_stored#14273, #active#14157, D, G
# reuses kernel_60ef4c4b6e9f4eb3a2202f4250f40957

# block kernel 83
# arguments: #D_new_new#14168 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#14168_use_dense#14269 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#14157_alt#14243 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#14156 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#14264 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#14273 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#14157 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#14168_alt#14256 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_new_new#14168_alt#14256, ##D_new_new#14168_use_dense#14269, ##active#14157_alt#14243, #D_new_new#14168, #D_prev#14156, #G_stored#14264, #G_stored#14273, #active#14157, D, G
# reuses kernel_47fbca5259f94fa3b0dc23db69e663a8

# block kernel 84
# arguments: ##active#14157_alt#14243 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#14168_use_dense#14269 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#14168 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#14156 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#14264 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#14273 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#14157 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#14168_alt#14256 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_new_new#14168_alt#14256, ##D_new_new#14168_use_dense#14269, ##active#14157_alt#14243, #D_new_new#14168, #D_prev#14156, #G_stored#14264, #G_stored#14273, #active#14157, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_af6e2c5e255448f2bf5ba4499ef362f9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v12)
        v9 .= Inf
        for v18 = 1:v10
            let v19 = v0[v18]
                if !isequal(v19,Inf)
                    for v20 = 1:v12
                        let v21 = v1[v20,v18]
                            if !isequal((v19 + v21),Inf)
                                v9[v20] <<min>>= (v19 + v21)
                            end
                        end
                    end
                end
            end
        end
        return v9,v2,v0,v3,v4,v5,v6,v7,v8,v1
    end
end)

# block kernel 85
# arguments: ##D_new_new#14168_use_dense#14269 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#14168_alt#14256 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#14157_alt#14243 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#14168 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#14156 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#14264 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#14273 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#14157 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#14168_in_dense#14258 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#14168_alt#14256, ##D_new_new#14168_in_dense#14258, ##active#14157_alt#14243, #D_new_new#14168, #D_prev#14156, #G_stored#14264, #G_stored#14273, #active#14157, D, G
# reuses kernel_96da373828a4499db4361c4ec5da5186

# block kernel 86
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_new_new#14168 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#14168_alt#14256 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#14168_in_dense#14258 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#14157_alt#14243 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#14156 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#14264 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#14273 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#14157 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#14168_alt#14256, ##D_new_new#14168_in_dense#14258, ##active#14157_alt#14243, #D_new_new#14168, #D_prev#14156, #G_stored#14264, #G_stored#14273, #active#14157, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = 1
    Finch.@finch_kernel function kernel_3024795f8b2d40a2a1c7e3368ddf80b5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        for v18 = 1:v10
            v0[v18] <<min>>= v1[v18]
        end
        return v2,v3,v4,v1,v5,v6,v7,v8,v0,v9
    end
end)

# block kernel 87
# arguments: #D_stored#14249 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#14168_stored#14250 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#14157_size#14248 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#14168_alt#14256 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#14168_in_dense#14258 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#14157_alt#14243 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#14168 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#14156 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#14264 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#14273 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#14157 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#14157_est#14251 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#14157_use_dense#14247 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#14168_alt#14256, ##D_new_new#14168_in_dense#14258, ##active#14157_alt#14243, ##active#14157_use_dense#14247, #D_new_new#14168, #D_prev#14156, #G_stored#14264, #G_stored#14273, #active#14157, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_b4fe31c091004a52a21f71eb8e357697(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v13[] := min(min(v0[],v1[]),v2[])
        v14[] := (v13[] > (0.04 * v2[]))
        return v3,v4,v5,v14,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 88
# arguments: #D_new_new#14168 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#14156 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#14168_alt#14256 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#14168_in_dense#14258 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#14157_alt#14243 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#14264 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#14273 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#14157 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14157_nnz_count#14246 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#14157_nnz_count#14246_local#17998 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##D_new_new#14168_alt#14256, ##D_new_new#14168_in_dense#14258, ##active#14157_alt#14243, #D_new_new#14168, #D_prev#14156, #G_stored#14264, #G_stored#14273, #active#14157, D, G, ##active#14157_nnz_count#14246
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = 1
    Finch.@finch_kernel function kernel_d7de9ba5d5264122b948bdcb1de47331(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v9 .= Inf
        v11 .= 0
        for v20 = 1:v12
            let v21 = v2[v20]
                let v22 = v1[v20]
                    let v23 = v0[v20]
                        v9[v20] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v23,Inf),!isequal(v22,v21)),v21,Inf)
                        v11[] += !isequal(ifelse(Finch.and(!isequal(v23,Inf),!isequal(v22,v21)),v21,Inf),Inf)
                    end
                end
            end
        end
        v10 .= 0
        v10[] := v11[]
        return v3,v4,v5,v0,v1,v6,v7,v9,v2,v8,v10
    end
end)

# block kernel 89
# arguments: ##active#14157_stored#14252 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#14157_size#14253 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#14168_alt#14256 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#14168_in_dense#14258 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#14157_alt#14243 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#14168 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#14156 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#14264 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#14273 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#14157 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#14157_use_dense#14247 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#14157_to_sparse#14254 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#14168_alt#14256, ##D_new_new#14168_in_dense#14258, ##active#14157_alt#14243, ##active#14157_to_sparse#14254, ##active#14157_use_dense#14247, #D_new_new#14168, #D_prev#14156, #G_stored#14264, #G_stored#14273, #active#14157, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_265d300d09364b5db07310cd37976b05(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12[] := (v0[] > (0.04 * v1[]))
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= !(v12[])
        return v2,v3,v4,v13,v12,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 90
# arguments: #active#14157 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#14168_alt#14256 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#14168_in_dense#14258 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#14157_use_dense#14247 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#14168 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#14156 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#14264 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#14273 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#14157_alt#14243 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_new_new#14168_alt#14256, ##D_new_new#14168_in_dense#14258, ##active#14157_alt#14243, ##active#14157_use_dense#14247, #D_new_new#14168, #D_prev#14156, #G_stored#14264, #G_stored#14273, #active#14157, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = 1
    Finch.@finch_kernel function kernel_91b7808709564fd8af8715c36a8bda30(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v10 .= Inf
        for v19 = 1:v11
            let v20 = v0[v19]
                if !isequal(v20,Inf)
                    v10[v19] <<Finch.initwrite(Inf)>>= v20
                end
            end
        end
        return v1,v2,v10,v3,v4,v5,v6,v7,v0,v8,v9
    end
end)

# block kernel 91
# arguments: #D_new_new#14168 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#14156 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#14168_alt#14256 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#14168_in_dense#14258 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#14157_use_dense#14247 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#14264 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#14273 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#14157 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#14157_alt#14243 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_new_new#14168_alt#14256, ##D_new_new#14168_in_dense#14258, ##active#14157_alt#14243, ##active#14157_use_dense#14247, #D_new_new#14168, #D_prev#14156, #G_stored#14264, #G_stored#14273, #active#14157, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = 1
    Finch.@finch_kernel function kernel_221be81bd1f84980988a546ef7d98002(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v10 .= Inf
        for v19 = 1:v11
            let v20 = v2[v19]
                let v21 = v1[v19]
                    let v22 = v0[v19]
                        if !isequal(ifelse(Finch.and(!isequal(v22,Inf),!isequal(v21,v20)),v20,Inf),Inf)
                            v10[v19] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v22,Inf),!isequal(v21,v20)),v20,Inf)
                        end
                    end
                end
            end
        end
        return v3,v4,v10,v5,v0,v1,v6,v7,v8,v2,v9
    end
end)

# block kernel 92
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#14168_alt#14256 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#14168_in_dense#14258 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#14157_alt#14243 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#14168 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#14156 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#14264 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#14273 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#14157 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#14168_alt#14256, ##D_new_new#14168_in_dense#14258, ##active#14157_alt#14243, #D_new_new#14168, #D_prev#14156, #G_stored#14264, #G_stored#14273, #active#14157, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = 1
    Finch.@finch_kernel function kernel_35cb1cfaec854da48c9f2286ba196d61(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        for v18 = 1:v10
            v0[v18] <<min>>= v1[v18]
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v0,v9
    end
end)

# block kernel 93
# arguments: #D_stored#14249 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#14168_stored#14250 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#14157_size#14248 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#14168_alt#14256 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#14168_in_dense#14258 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#14157_alt#14243 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#14168 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#14156 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#14264 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#14273 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#14157 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#14157_est#14251 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#14157_use_dense#14247 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#14168_alt#14256, ##D_new_new#14168_in_dense#14258, ##active#14157_alt#14243, ##active#14157_use_dense#14247, #D_new_new#14168, #D_prev#14156, #G_stored#14264, #G_stored#14273, #active#14157, D, G
# reuses kernel_b4fe31c091004a52a21f71eb8e357697

# block kernel 94
# arguments: ##D_new_new#14168_alt#14256 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#14156 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#14168_in_dense#14258 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#14157_alt#14243 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#14168 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#14264 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#14273 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#14157 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14157_nnz_count#14246 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#14157_nnz_count#14246_local#18168 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##D_new_new#14168_alt#14256, ##D_new_new#14168_in_dense#14258, ##active#14157_alt#14243, #D_new_new#14168, #D_prev#14156, #G_stored#14264, #G_stored#14273, #active#14157, D, G, ##active#14157_nnz_count#14246
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = 1
    Finch.@finch_kernel function kernel_d6fe5c7c25454fb7bbd0d84bcf9e19c6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v9 .= Inf
        v11 .= 0
        for v20 = 1:v12
            let v21 = v2[v20]
                let v22 = v1[v20]
                    let v23 = v0[v20]
                        v9[v20] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v23,Inf),!isequal(v22,v21)),v21,Inf)
                        v11[] += !isequal(ifelse(Finch.and(!isequal(v23,Inf),!isequal(v22,v21)),v21,Inf),Inf)
                    end
                end
            end
        end
        v10 .= 0
        v10[] := v11[]
        return v0,v3,v4,v5,v1,v6,v7,v9,v2,v8,v10
    end
end)

# block kernel 95
# arguments: ##active#14157_stored#14252 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#14157_size#14253 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#14168_alt#14256 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#14168_in_dense#14258 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#14157_alt#14243 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#14168 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#14156 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#14264 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#14273 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#14157 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#14157_use_dense#14247 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#14157_to_sparse#14254 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#14168_alt#14256, ##D_new_new#14168_in_dense#14258, ##active#14157_alt#14243, ##active#14157_to_sparse#14254, ##active#14157_use_dense#14247, #D_new_new#14168, #D_prev#14156, #G_stored#14264, #G_stored#14273, #active#14157, D, G
# reuses kernel_265d300d09364b5db07310cd37976b05

# block kernel 96
# arguments: #active#14157 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#14168_alt#14256 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#14168_in_dense#14258 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#14157_use_dense#14247 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#14168 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#14156 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#14264 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#14273 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#14157_alt#14243 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_new_new#14168_alt#14256, ##D_new_new#14168_in_dense#14258, ##active#14157_alt#14243, ##active#14157_use_dense#14247, #D_new_new#14168, #D_prev#14156, #G_stored#14264, #G_stored#14273, #active#14157, D, G
# reuses kernel_91b7808709564fd8af8715c36a8bda30

# block kernel 97
# arguments: ##D_new_new#14168_alt#14256 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#14156 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#14168_in_dense#14258 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#14157_use_dense#14247 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#14168 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#14264 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#14273 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#14157 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#14157_alt#14243 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_new_new#14168_alt#14256, ##D_new_new#14168_in_dense#14258, ##active#14157_alt#14243, ##active#14157_use_dense#14247, #D_new_new#14168, #D_prev#14156, #G_stored#14264, #G_stored#14273, #active#14157, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = 1
    Finch.@finch_kernel function kernel_e51faee7fde94dac9f7dbfc6ca1f2ecf(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v10 .= Inf
        for v19 = 1:v11
            let v20 = v2[v19]
                let v21 = v1[v19]
                    let v22 = v0[v19]
                        if !isequal(ifelse(Finch.and(!isequal(v22,Inf),!isequal(v21,v20)),v20,Inf),Inf)
                            v10[v19] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v22,Inf),!isequal(v21,v20)),v20,Inf)
                        end
                    end
                end
            end
        end
        return v0,v3,v10,v4,v5,v1,v6,v7,v8,v2,v9
    end
end)

# block kernel 98
# arguments: ##active#14157_use_dense#14247 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#14168_alt#14256 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#14168_in_dense#14258 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#14157_alt#14243 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#14168 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#14156 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#14264 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#14273 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#14157 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#14157_in_dense#14245 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#14168_alt#14256, ##D_new_new#14168_in_dense#14258, ##active#14157_alt#14243, ##active#14157_in_dense#14245, ##active#14157_use_dense#14247, #D_new_new#14168, #D_prev#14156, #G_stored#14264, #G_stored#14273, #active#14157, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_edaa2fd1a70b42008358ada244067e3d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v11,v0,v4,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 99
# arguments: #active#14157 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#14156 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#14168_alt#14256 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#14168_in_dense#14258 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#14157_alt#14243 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#14157_in_dense#14245 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#14168 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#14264 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#14273 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#14169 :: FiberTensorFType(ElementLevelFType(fv=False)), ##changed#14169_local#18303 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##D_new_new#14168_alt#14256, ##D_new_new#14168_in_dense#14258, ##active#14157_alt#14243, ##active#14157_in_dense#14245, #D_new_new#14168, #D_prev#14156, #G_stored#14264, #G_stored#14273, #active#14157, #changed#14169, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Scalar{false, Bool}(false)
        v13 = 1
    Finch.@finch_kernel function kernel_7ed7c9d798d8499189b0804c29548779(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12 .= false
        for v21 = 1:v13
            let v22 = v0[v21]
                if !isequal(v22,Inf)
                    v2[v21] := v1[v21]
                end
                v12[] |= !isequal(v22,Inf)
            end
        end
        v11 .= false
        v11[] := v12[]
        return v3,v4,v5,v6,v7,v2,v8,v9,v0,v11,v1,v10
    end
end)

# block kernel 100
# arguments: ##active#14157_alt#14243 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#14156 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#14168_alt#14256 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#14168_in_dense#14258 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#14157_in_dense#14245 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#14168 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#14264 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#14273 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#14157 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#14169 :: FiberTensorFType(ElementLevelFType(fv=False)), ##changed#14169_local#18340 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##D_new_new#14168_alt#14256, ##D_new_new#14168_in_dense#14258, ##active#14157_alt#14243, ##active#14157_in_dense#14245, #D_new_new#14168, #D_prev#14156, #G_stored#14264, #G_stored#14273, #active#14157, #changed#14169, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Scalar{false, Bool}(false)
        v13 = 1
    Finch.@finch_kernel function kernel_62131f7fe2d643218089066bbe6359aa(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12 .= false
        for v21 = 1:v13
            let v22 = v0[v21]
                if !isequal(v22,Inf)
                    v2[v21] := v1[v21]
                end
                v12[] |= !isequal(v22,Inf)
            end
        end
        v11 .= false
        v11[] := v12[]
        return v3,v4,v0,v5,v6,v2,v7,v8,v9,v11,v1,v10
    end
end)

# block kernel 101
# arguments: ##active#14157_in_dense#14245 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#14168_in_dense#14258 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14157_in_alt#14255 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#14168_in_dense#14258, ##active#14157_in_alt#14255, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_b288d895e0054e67afef326d3ea84a45(v0,v1,v2,v3)
        v3 .= false
        v3[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v3,v2
    end
end)

# block kernel 102
# arguments: ##D_new_new#14168_in_dense#14258 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#14168_in_alt#14278 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#14168_in_alt#14278, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_4cb988eb0b90475cb11e864d6b615c55(v0,v1,v2)
        v2 .= false
        v2[] <<Finch.initwrite(false)>>= !(v0[])
        return v2,v1
    end
end)

glam_alloc_1() = Finch.Tensor(Finch.ElementLevel(true, Vector{Bool}(undef, 1)))
const GLAM_POOL_1 = glam_pool(typeof(glam_alloc_1()))
glam_alloc_2() = Finch.Tensor(Finch.ElementLevel(false, Vector{Bool}(undef, 1)))
const GLAM_POOL_2 = glam_pool(typeof(glam_alloc_2()))
glam_alloc_3() = Finch.Tensor(Finch.ElementLevel(0.0, Vector{Float64}(undef, 1)))
const GLAM_POOL_3 = glam_pool(typeof(glam_alloc_3()))
glam_alloc_4() = Finch.Tensor(Finch.ElementLevel(Inf, Vector{Float64}(undef, 1)))
const GLAM_POOL_4 = glam_pool(typeof(glam_alloc_4()))
glam_alloc_5() = Finch.Tensor(Finch.ElementLevel(0, Vector{Int64}(undef, 1)))
const GLAM_POOL_5 = glam_pool(typeof(glam_alloc_5()))
glam_alloc_6(d1) = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Vector{Float64}(undef, d1)), d1))
const GLAM_POOL_6 = glam_pool(typeof(glam_alloc_6(1)))
glam_alloc_7(d1) = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), d1)), d1, Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, d1), Finch.PlusOneVector(Int64[])))
const GLAM_POOL_7 = glam_pool(typeof(glam_alloc_7(1)))
glam_alloc_8(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), 0)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_8 = glam_pool(typeof(glam_alloc_8(1, 1)))

function sssp(G, source)
    local nG0, D, D_new, _ok_14148, _condition_14149, __ok_14148_local_14297, _delta_14120, _start_14121, __start_14121_local_14312, _init_arg_14123, _D_bucket_14122, _ok_14130, _condition_14147, __delta_14120_local_14360, __ok_14130_local_14363, _D_reached_14135, _bucket_14131, _remaining_14132, _condition_14137, _init_arg_14160, _active_14151, __active_14151_nnz_count_14176, _init_arg_14162, __D_reached_14135_new_14158, ___D_reached_14135_new_14158_nnz_count_14188, _init_arg_14174, __active_14151_alt_14173, _init_arg_14186, ___D_reached_14135_new_14158_alt_14185, _G_stored_14193, _G_stored_14202, _lo_14133, _hi_14134, __D_bucket_14122_prev_14150, _changed_14159, __active_14151_in_dense_14175, ___D_reached_14135_new_14158_in_dense_14187, __lo_14133_local_14466, __hi_14134_local_14469, ___active_14151_nnz_count_14176_local_14472, ___D_reached_14135_new_14158_size_14190, __active_14151_stored_14191, _G_size_14192, ___D_reached_14135_new_14158_est_14194, ___D_reached_14135_new_14158_use_dense_14189, ____D_reached_14135_new_14158_nnz_count_14188_local_14594, ___D_reached_14135_new_14158_stored_14195, ___D_reached_14135_new_14158_size_14196, ___D_reached_14135_new_14158_to_sparse_14197, ___D_reached_14135_new_14158_size_14199, ___active_14151_alt_14173_stored_14200, _G_size_14201, ___D_reached_14135_new_14158_est_14203, ___D_reached_14135_new_14158_use_dense_14198, ____D_reached_14135_new_14158_nnz_count_14188_local_14847, ___D_reached_14135_new_14158_stored_14204, ___D_reached_14135_new_14158_size_14205, ___D_reached_14135_new_14158_to_sparse_14206, __active_14151_size_14178, ___D_reached_14135_new_14158_stored_14179, __active_14151_est_14180, __active_14151_use_dense_14177, __lo_14133_local_15220, __hi_14134_local_15223, ___active_14151_nnz_count_14176_local_15226, __active_14151_stored_14181, __active_14151_size_14182, __active_14151_to_sparse_14183, __lo_14133_local_15270, __hi_14134_local_15273, __lo_14133_local_15450, __hi_14134_local_15453, ___active_14151_nnz_count_14176_local_15456, __lo_14133_local_15500, __hi_14134_local_15503, __lo_14133_local_15637, __hi_14134_local_15640, __changed_14159_local_15643, __lo_14133_local_15690, __hi_14134_local_15693, __changed_14159_local_15696, __active_14151_in_alt_14184, ___D_reached_14135_new_14158_in_alt_14207, ____D_reached_14135_new_14158_nnz_count_14188_local_15758, __bucket_14131_local_15792, __start_14121_local_15795, __delta_14120_local_15798, __remaining_14132_local_15801, _G_L_14124, _G_H_14127, __delta_14120_local_14394, _D_reached_14142, _bucket_14138, _remaining_14139, _condition_14146, _init_arg_14165, _active_14153, __active_14153_nnz_count_14211, _init_arg_14167, __D_reached_14142_new_14163, ___D_reached_14142_new_14163_nnz_count_14223, _init_arg_14209, __active_14153_alt_14208, _init_arg_14221, ___D_reached_14142_new_14163_alt_14220, __G_L_14124_stored_14228, __G_L_14124_stored_14237, _lo_14140, _hi_14141, __D_bucket_14122_prev_14152, _changed_14164, __active_14153_in_dense_14210, ___D_reached_14142_new_14163_in_dense_14222, __lo_14140_local_15881, __hi_14141_local_15884, ___active_14153_nnz_count_14211_local_15887, ___D_reached_14142_new_14163_size_14225, __active_14153_stored_14226, __G_L_14124_size_14227, ___D_reached_14142_new_14163_est_14229, ___D_reached_14142_new_14163_use_dense_14224, ____D_reached_14142_new_14163_nnz_count_14223_local_16025, ___D_reached_14142_new_14163_stored_14230, ___D_reached_14142_new_14163_size_14231, ___D_reached_14142_new_14163_to_sparse_14232, ___D_reached_14142_new_14163_size_14234, ___active_14153_alt_14208_stored_14235, __G_L_14124_size_14236, ___D_reached_14142_new_14163_est_14238, ___D_reached_14142_new_14163_use_dense_14233, ____D_reached_14142_new_14163_nnz_count_14223_local_16302, ___D_reached_14142_new_14163_stored_14239, ___D_reached_14142_new_14163_size_14240, ___D_reached_14142_new_14163_to_sparse_14241, __active_14153_size_14213, ___D_reached_14142_new_14163_stored_14214, __active_14153_est_14215, __active_14153_use_dense_14212, __lo_14140_local_16711, __hi_14141_local_16714, ___active_14153_nnz_count_14211_local_16717, __active_14153_stored_14216, __active_14153_size_14217, __active_14153_to_sparse_14218, __lo_14140_local_16765, __hi_14141_local_16768, __lo_14140_local_16961, __hi_14141_local_16964, ___active_14153_nnz_count_14211_local_16967, __lo_14140_local_17015, __hi_14141_local_17018, __lo_14140_local_17164, __hi_14141_local_17167, __changed_14164_local_17170, __lo_14140_local_17221, __hi_14141_local_17224, __changed_14164_local_17227, __active_14153_in_alt_14219, ___D_reached_14142_new_14163_in_alt_14242, ____D_reached_14142_new_14163_nnz_count_14223_local_17305, _D_reached_heavy_14144, __lo_14140_local_17357, __hi_14141_local_17360, __bucket_14138_local_17363, __start_14121_local_17366, __delta_14120_local_17369, __remaining_14139_local_17372, _active_14157, _D_prev_14156, __active_14157_nnz_count_14246, ___active_14157_nnz_count_14246_local_14335, _init_arg_14172, _D_new_new_14168, __D_new_new_14168_nnz_count_14259, _changed_14169, _init_arg_14244, __active_14157_alt_14243, __active_14157_in_dense_14245, _init_arg_14257, __D_new_new_14168_alt_14256, __D_new_new_14168_in_dense_14258, _G_stored_14264, _G_stored_14273, __D_new_new_14168_size_14261, __active_14157_stored_14262, _G_size_14263, __D_new_new_14168_est_14265, __D_new_new_14168_use_dense_14260, ___D_new_new_14168_nnz_count_14259_local_17520, __D_new_new_14168_stored_14266, __D_new_new_14168_size_14267, __D_new_new_14168_to_sparse_14268, __D_new_new_14168_size_14270, ___active_14157_alt_14243_stored_14271, _G_size_14272, __D_new_new_14168_est_14274, __D_new_new_14168_use_dense_14269, ___D_new_new_14168_nnz_count_14259_local_17713, __D_new_new_14168_stored_14275, __D_new_new_14168_size_14276, __D_new_new_14168_to_sparse_14277, __active_14157_size_14248, _D_stored_14249, __D_new_new_14168_stored_14250, __active_14157_est_14251, __active_14157_use_dense_14247, ___active_14157_nnz_count_14246_local_17998, __active_14157_stored_14252, __active_14157_size_14253, __active_14157_to_sparse_14254, ___active_14157_nnz_count_14246_local_18168, __changed_14169_local_18303, __changed_14169_local_18340, __active_14157_in_alt_14255, __D_new_new_14168_in_alt_14278
    glam_args = (G, source, )
    nG0 = glam_size(G, 0)
    D = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(nG0[]))), Int(nG0[])))
    D_new = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(nG0[]))), Int(nG0[])))
    nG0 = glam_release!(nG0, glam_args)
    _ok_14148 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _condition_14149 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    __ok_14148_local_14297 = Finch.Scalar{true, Bool}(true)
    (_condition_14149, D, D_new, G, ) = kernel_b6daf1b2a56d4d05aea0872c20f0ee4e(D, source, G, D_new, _ok_14148, _condition_14149, __ok_14148_local_14297, finch_size(G, 0), finch_size(G, 1))
    __ok_14148_local_14297 = glam_release!(__ok_14148_local_14297, glam_args)
    _ok_14148 = glam_release!(_ok_14148, glam_args)
    if _condition_14149[]
        _condition_14149 = glam_release!(_condition_14149, glam_args)
        _delta_14120 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        _start_14121 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        __start_14121_local_14312 = Finch.Scalar{Inf, Float64}(Inf)
        (_delta_14120, _start_14121, D, G, ) = kernel_2550b8a3ac8b4a749debca64c84ba33f(D, G, _delta_14120, _start_14121, __start_14121_local_14312, finch_size(D, 0))
        __start_14121_local_14312 = glam_release!(__start_14121_local_14312, glam_args)
        D_new = glam_release!(D_new, glam_args)
        _init_arg_14123 = glam_size(D, 0)
        _D_bucket_14122 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_14123[]))), Int(_init_arg_14123[])))
        _ok_14130 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        _condition_14147 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        __delta_14120_local_14360 = Finch.Scalar{0.0, Float64}(0.0)
        __ok_14130_local_14363 = Finch.Scalar{true, Bool}(true)
        (_D_bucket_14122, _condition_14147, _delta_14120, _init_arg_14123, _start_14121, D, G, ) = kernel_4981e3765e78437886902c49a5e41377(G, _delta_14120, _D_bucket_14122, _init_arg_14123, _start_14121, D, _ok_14130, _condition_14147, __delta_14120_local_14360, __ok_14130_local_14363, finch_size(G, 0), finch_size(G, 1))
        __delta_14120_local_14360 = glam_release!(__delta_14120_local_14360, glam_args)
        __ok_14130_local_14363 = glam_release!(__ok_14130_local_14363, glam_args)
        _ok_14130 = glam_release!(_ok_14130, glam_args)
        if _condition_14147[]
            _condition_14147 = glam_release!(_condition_14147, glam_args)
            _D_reached_14135 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_14123[]))), Int(_init_arg_14123[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_14123[])), Finch.PlusOneVector(Int64[])))
            _init_arg_14123 = glam_release!(_init_arg_14123, glam_args)
            _bucket_14131 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _remaining_14132 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _condition_14137 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (_D_bucket_14122, _D_reached_14135, _bucket_14131, _condition_14137, _delta_14120, _start_14121, D, G, ) = kernel_8f2674e089984416a1f0b95fcaaae535(_D_bucket_14122, _D_reached_14135, _delta_14120, _start_14121, D, G, _bucket_14131, _remaining_14132, _condition_14137)
            _remaining_14132 = glam_release!(_remaining_14132, glam_args)
            _init_arg_14160 = glam_size(_D_bucket_14122, 0)
            _D_bucket_14122 = glam_release!(_D_bucket_14122, glam_args)
            _active_14151 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_14160[]))), Int(_init_arg_14160[])))
            _init_arg_14160 = glam_release!(_init_arg_14160, glam_args)
            __active_14151_nnz_count_14176 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
            __active_14151_nnz_count_14176 = glam_release!(__active_14151_nnz_count_14176, glam_args)
            _init_arg_14162 = glam_size(_D_reached_14135, 0)
            _D_reached_14135 = glam_release!(_D_reached_14135, glam_args)
            __D_reached_14135_new_14158 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_14162[]))), Int(_init_arg_14162[])))
            _init_arg_14162 = glam_release!(_init_arg_14162, glam_args)
            ___D_reached_14135_new_14158_nnz_count_14188 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
            _init_arg_14174 = glam_size(_active_14151, 0)
            _active_14151 = glam_release!(_active_14151, glam_args)
            __active_14151_alt_14173 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_14174[]))), Int(_init_arg_14174[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_14174[])), Finch.PlusOneVector(Int64[])))
            _init_arg_14174 = glam_release!(_init_arg_14174, glam_args)
            _init_arg_14186 = glam_size(__D_reached_14135_new_14158, 0)
            ___D_reached_14135_new_14158_alt_14185 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_14186[]))), Int(_init_arg_14186[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_14186[])), Finch.PlusOneVector(Int64[])))
            _init_arg_14186 = glam_release!(_init_arg_14186, glam_args)
            _G_stored_14193 = glam_dimension_size(G, 1)
            _G_stored_14202 = glam_dimension_size(G, 1)
            while _condition_14137[]
                _condition_14137 = glam_release!(_condition_14137, glam_args)
                _lo_14133 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _hi_14134 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _active_14151 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                __D_bucket_14122_prev_14150 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                _changed_14159 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                __active_14151_in_dense_14175 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___D_reached_14135_new_14158_in_dense_14187 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                __active_14151_nnz_count_14176 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                __lo_14133_local_14466 = Finch.Scalar{0.0, Float64}(0.0)
                __hi_14134_local_14469 = Finch.Scalar{0.0, Float64}(0.0)
                ___active_14151_nnz_count_14176_local_14472 = Finch.Scalar{0, Int64}(0)
                (___D_reached_14135_new_14158_alt_14185, ___D_reached_14135_new_14158_in_dense_14187, __D_bucket_14122_prev_14150, __D_reached_14135_new_14158, __active_14151_alt_14173, __active_14151_in_dense_14175, _G_stored_14193, _G_stored_14202, _active_14151, _bucket_14131, _changed_14159, _delta_14120, _hi_14134, _lo_14133, _start_14121, D, G, __active_14151_nnz_count_14176, ) = kernel_35652698741c4941a1e17be29cb64fda(_start_14121, _bucket_14131, _delta_14120, D, ___D_reached_14135_new_14158_alt_14185, __D_reached_14135_new_14158, __active_14151_alt_14173, _G_stored_14193, _G_stored_14202, G, _lo_14133, _hi_14134, _active_14151, __D_bucket_14122_prev_14150, _changed_14159, __active_14151_in_dense_14175, ___D_reached_14135_new_14158_in_dense_14187, __active_14151_nnz_count_14176, __lo_14133_local_14466, __hi_14134_local_14469, ___active_14151_nnz_count_14176_local_14472, finch_size(D, 0))
                ___active_14151_nnz_count_14176_local_14472 = glam_release!(___active_14151_nnz_count_14176_local_14472, glam_args)
                __hi_14134_local_14469 = glam_release!(__hi_14134_local_14469, glam_args)
                __lo_14133_local_14466 = glam_release!(__lo_14133_local_14466, glam_args)
                while _changed_14159[]
                    _changed_14159 = glam_release!(_changed_14159, glam_args)
                    ___D_reached_14135_new_14158_in_dense_14187 = glam_release!(___D_reached_14135_new_14158_in_dense_14187, glam_args)
                    if __active_14151_in_dense_14175[]
                        __active_14151_in_dense_14175 = glam_release!(__active_14151_in_dense_14175, glam_args)
                        ___D_reached_14135_new_14158_size_14190 = glam_size(__D_reached_14135_new_14158, 0)
                        __active_14151_stored_14191 = glam_nnz(_active_14151, __active_14151_nnz_count_14176, 0)
                        _G_size_14192 = glam_size(G, 0)
                        ___D_reached_14135_new_14158_est_14194 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        ___D_reached_14135_new_14158_use_dense_14189 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (___D_reached_14135_new_14158_alt_14185, ___D_reached_14135_new_14158_use_dense_14189, __D_bucket_14122_prev_14150, __D_reached_14135_new_14158, __active_14151_alt_14173, _G_stored_14193, _G_stored_14202, _active_14151, _bucket_14131, _delta_14120, _hi_14134, _lo_14133, _start_14121, D, G, ) = kernel_b367fb329763447f8199c41e3725983c(__active_14151_stored_14191, _G_size_14192, _G_stored_14193, ___D_reached_14135_new_14158_size_14190, ___D_reached_14135_new_14158_alt_14185, __D_bucket_14122_prev_14150, __D_reached_14135_new_14158, __active_14151_alt_14173, _G_stored_14202, _active_14151, _bucket_14131, _delta_14120, _hi_14134, _lo_14133, _start_14121, D, G, ___D_reached_14135_new_14158_est_14194, ___D_reached_14135_new_14158_use_dense_14189)
                        ___D_reached_14135_new_14158_est_14194 = glam_release!(___D_reached_14135_new_14158_est_14194, glam_args)
                        ___D_reached_14135_new_14158_size_14190 = glam_release!(___D_reached_14135_new_14158_size_14190, glam_args)
                        __active_14151_stored_14191 = glam_release!(__active_14151_stored_14191, glam_args)
                        _G_size_14192 = glam_release!(_G_size_14192, glam_args)
                        if ___D_reached_14135_new_14158_use_dense_14189[]
                            ___D_reached_14135_new_14158_nnz_count_14188 = glam_release!(___D_reached_14135_new_14158_nnz_count_14188, glam_args)
                            __D_reached_14135_new_14158 = glam_release!(__D_reached_14135_new_14158, glam_args)
                            __D_reached_14135_new_14158 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(G, 1), ))
                            ___D_reached_14135_new_14158_nnz_count_14188 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                            ____D_reached_14135_new_14158_nnz_count_14188_local_14594 = Finch.Scalar{0, Int64}(0)
                            (___D_reached_14135_new_14158_alt_14185, __D_bucket_14122_prev_14150, __D_reached_14135_new_14158, __active_14151_alt_14173, _G_stored_14193, _G_stored_14202, _active_14151, _bucket_14131, _delta_14120, _hi_14134, _lo_14133, _start_14121, D, G, ___D_reached_14135_new_14158_nnz_count_14188, ) = kernel_79ea4d9c30bd469492c2290e02b8ecb8(_active_14151, G, ___D_reached_14135_new_14158_alt_14185, __D_bucket_14122_prev_14150, __active_14151_alt_14173, _G_stored_14193, _G_stored_14202, _bucket_14131, _delta_14120, _hi_14134, _lo_14133, _start_14121, D, __D_reached_14135_new_14158, ___D_reached_14135_new_14158_nnz_count_14188, ____D_reached_14135_new_14158_nnz_count_14188_local_14594, finch_size(_active_14151, 0), finch_size(G, 1))
                            ____D_reached_14135_new_14158_nnz_count_14188_local_14594 = glam_release!(____D_reached_14135_new_14158_nnz_count_14188_local_14594, glam_args)
                            ___D_reached_14135_new_14158_use_dense_14189 = glam_release!(___D_reached_14135_new_14158_use_dense_14189, glam_args)
                            ___D_reached_14135_new_14158_stored_14195 = glam_nnz(__D_reached_14135_new_14158, ___D_reached_14135_new_14158_nnz_count_14188, 0)
                            ___D_reached_14135_new_14158_size_14196 = glam_size(__D_reached_14135_new_14158, 0)
                            ___D_reached_14135_new_14158_use_dense_14189 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            ___D_reached_14135_new_14158_to_sparse_14197 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            (___D_reached_14135_new_14158_alt_14185, ___D_reached_14135_new_14158_to_sparse_14197, ___D_reached_14135_new_14158_use_dense_14189, __D_bucket_14122_prev_14150, __D_reached_14135_new_14158, __active_14151_alt_14173, _G_stored_14193, _G_stored_14202, _active_14151, _bucket_14131, _delta_14120, _hi_14134, _lo_14133, _start_14121, D, G, ) = kernel_1164d4f9e2fa4b35bc80f4ef8ec79c16(___D_reached_14135_new_14158_stored_14195, ___D_reached_14135_new_14158_size_14196, ___D_reached_14135_new_14158_alt_14185, __D_bucket_14122_prev_14150, __D_reached_14135_new_14158, __active_14151_alt_14173, _G_stored_14193, _G_stored_14202, _active_14151, _bucket_14131, _delta_14120, _hi_14134, _lo_14133, _start_14121, D, G, ___D_reached_14135_new_14158_use_dense_14189, ___D_reached_14135_new_14158_to_sparse_14197)
                            ___D_reached_14135_new_14158_size_14196 = glam_release!(___D_reached_14135_new_14158_size_14196, glam_args)
                            ___D_reached_14135_new_14158_stored_14195 = glam_release!(___D_reached_14135_new_14158_stored_14195, glam_args)
                            if ___D_reached_14135_new_14158_to_sparse_14197[]
                                ___D_reached_14135_new_14158_to_sparse_14197 = glam_release!(___D_reached_14135_new_14158_to_sparse_14197, glam_args)
                                ___D_reached_14135_new_14158_alt_14185 = glam_release!(___D_reached_14135_new_14158_alt_14185, glam_args)
                                ___D_reached_14135_new_14158_alt_14185 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_reached_14135_new_14158, 0), ))
                                (___D_reached_14135_new_14158_alt_14185, ___D_reached_14135_new_14158_use_dense_14189, __D_bucket_14122_prev_14150, __D_reached_14135_new_14158, __active_14151_alt_14173, _G_stored_14193, _G_stored_14202, _active_14151, _bucket_14131, _delta_14120, _hi_14134, _lo_14133, _start_14121, D, G, ) = kernel_08148579a08a43019b1a4bf2741b43fa(__D_reached_14135_new_14158, ___D_reached_14135_new_14158_use_dense_14189, __D_bucket_14122_prev_14150, __active_14151_alt_14173, _G_stored_14193, _G_stored_14202, _active_14151, _bucket_14131, _delta_14120, _hi_14134, _lo_14133, _start_14121, D, G, ___D_reached_14135_new_14158_alt_14185, finch_size(__D_reached_14135_new_14158, 0))
                            else
                                ___D_reached_14135_new_14158_to_sparse_14197 = glam_release!(___D_reached_14135_new_14158_to_sparse_14197, glam_args)
                            end
                        else
                            ___D_reached_14135_new_14158_alt_14185 = glam_release!(___D_reached_14135_new_14158_alt_14185, glam_args)
                            ___D_reached_14135_new_14158_alt_14185 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(G, 1), ))
                            (___D_reached_14135_new_14158_alt_14185, ___D_reached_14135_new_14158_use_dense_14189, __D_bucket_14122_prev_14150, __D_reached_14135_new_14158, __active_14151_alt_14173, _G_stored_14193, _G_stored_14202, _active_14151, _bucket_14131, _delta_14120, _hi_14134, _lo_14133, _start_14121, D, G, ) = kernel_5474a2ac1ea24489abdf10ec81085c91(_active_14151, G, ___D_reached_14135_new_14158_use_dense_14189, __D_bucket_14122_prev_14150, __D_reached_14135_new_14158, __active_14151_alt_14173, _G_stored_14193, _G_stored_14202, _bucket_14131, _delta_14120, _hi_14134, _lo_14133, _start_14121, D, ___D_reached_14135_new_14158_alt_14185, finch_size(_active_14151, 0), finch_size(G, 1))
                        end
                        ___D_reached_14135_new_14158_in_dense_14187 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (___D_reached_14135_new_14158_alt_14185, ___D_reached_14135_new_14158_in_dense_14187, __D_bucket_14122_prev_14150, __D_reached_14135_new_14158, __active_14151_alt_14173, _G_stored_14193, _G_stored_14202, _active_14151, _bucket_14131, _delta_14120, _hi_14134, _lo_14133, _start_14121, D, G, ) = kernel_449fb5a555834051a3355f30d88a8e39(___D_reached_14135_new_14158_use_dense_14189, ___D_reached_14135_new_14158_alt_14185, __D_bucket_14122_prev_14150, __D_reached_14135_new_14158, __active_14151_alt_14173, _G_stored_14193, _G_stored_14202, _active_14151, _bucket_14131, _delta_14120, _hi_14134, _lo_14133, _start_14121, D, G, ___D_reached_14135_new_14158_in_dense_14187)
                        ___D_reached_14135_new_14158_use_dense_14189 = glam_release!(___D_reached_14135_new_14158_use_dense_14189, glam_args)
                    else
                        __active_14151_in_dense_14175 = glam_release!(__active_14151_in_dense_14175, glam_args)
                        ___D_reached_14135_new_14158_size_14199 = glam_size(__D_reached_14135_new_14158, 0)
                        ___active_14151_alt_14173_stored_14200 = glam_dimension_size(__active_14151_alt_14173, 0)
                        _G_size_14201 = glam_size(G, 0)
                        ___D_reached_14135_new_14158_est_14203 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        ___D_reached_14135_new_14158_use_dense_14198 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (___D_reached_14135_new_14158_alt_14185, ___D_reached_14135_new_14158_use_dense_14198, __D_bucket_14122_prev_14150, __D_reached_14135_new_14158, __active_14151_alt_14173, _G_stored_14193, _G_stored_14202, _active_14151, _bucket_14131, _delta_14120, _hi_14134, _lo_14133, _start_14121, D, G, ) = kernel_c75b08fc292b4f08b194fff2684af603(___active_14151_alt_14173_stored_14200, _G_size_14201, _G_stored_14202, ___D_reached_14135_new_14158_size_14199, ___D_reached_14135_new_14158_alt_14185, __D_bucket_14122_prev_14150, __D_reached_14135_new_14158, __active_14151_alt_14173, _G_stored_14193, _active_14151, _bucket_14131, _delta_14120, _hi_14134, _lo_14133, _start_14121, D, G, ___D_reached_14135_new_14158_est_14203, ___D_reached_14135_new_14158_use_dense_14198)
                        ___D_reached_14135_new_14158_est_14203 = glam_release!(___D_reached_14135_new_14158_est_14203, glam_args)
                        ___D_reached_14135_new_14158_size_14199 = glam_release!(___D_reached_14135_new_14158_size_14199, glam_args)
                        ___active_14151_alt_14173_stored_14200 = glam_release!(___active_14151_alt_14173_stored_14200, glam_args)
                        _G_size_14201 = glam_release!(_G_size_14201, glam_args)
                        if ___D_reached_14135_new_14158_use_dense_14198[]
                            ___D_reached_14135_new_14158_nnz_count_14188 = glam_release!(___D_reached_14135_new_14158_nnz_count_14188, glam_args)
                            __D_reached_14135_new_14158 = glam_release!(__D_reached_14135_new_14158, glam_args)
                            __D_reached_14135_new_14158 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(G, 1), ))
                            ___D_reached_14135_new_14158_nnz_count_14188 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                            ____D_reached_14135_new_14158_nnz_count_14188_local_14847 = Finch.Scalar{0, Int64}(0)
                            (___D_reached_14135_new_14158_alt_14185, __D_bucket_14122_prev_14150, __D_reached_14135_new_14158, __active_14151_alt_14173, _G_stored_14193, _G_stored_14202, _active_14151, _bucket_14131, _delta_14120, _hi_14134, _lo_14133, _start_14121, D, G, ___D_reached_14135_new_14158_nnz_count_14188, ) = kernel_40d00f713dba4112bf5780df66328de2(__active_14151_alt_14173, G, ___D_reached_14135_new_14158_alt_14185, __D_bucket_14122_prev_14150, _G_stored_14193, _G_stored_14202, _active_14151, _bucket_14131, _delta_14120, _hi_14134, _lo_14133, _start_14121, D, __D_reached_14135_new_14158, ___D_reached_14135_new_14158_nnz_count_14188, ____D_reached_14135_new_14158_nnz_count_14188_local_14847, finch_size(__active_14151_alt_14173, 0), finch_size(G, 1))
                            ____D_reached_14135_new_14158_nnz_count_14188_local_14847 = glam_release!(____D_reached_14135_new_14158_nnz_count_14188_local_14847, glam_args)
                            ___D_reached_14135_new_14158_use_dense_14198 = glam_release!(___D_reached_14135_new_14158_use_dense_14198, glam_args)
                            ___D_reached_14135_new_14158_stored_14204 = glam_nnz(__D_reached_14135_new_14158, ___D_reached_14135_new_14158_nnz_count_14188, 0)
                            ___D_reached_14135_new_14158_size_14205 = glam_size(__D_reached_14135_new_14158, 0)
                            ___D_reached_14135_new_14158_use_dense_14198 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            ___D_reached_14135_new_14158_to_sparse_14206 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            (___D_reached_14135_new_14158_alt_14185, ___D_reached_14135_new_14158_to_sparse_14206, ___D_reached_14135_new_14158_use_dense_14198, __D_bucket_14122_prev_14150, __D_reached_14135_new_14158, __active_14151_alt_14173, _G_stored_14193, _G_stored_14202, _active_14151, _bucket_14131, _delta_14120, _hi_14134, _lo_14133, _start_14121, D, G, ) = kernel_1164d4f9e2fa4b35bc80f4ef8ec79c16(___D_reached_14135_new_14158_stored_14204, ___D_reached_14135_new_14158_size_14205, ___D_reached_14135_new_14158_alt_14185, __D_bucket_14122_prev_14150, __D_reached_14135_new_14158, __active_14151_alt_14173, _G_stored_14193, _G_stored_14202, _active_14151, _bucket_14131, _delta_14120, _hi_14134, _lo_14133, _start_14121, D, G, ___D_reached_14135_new_14158_use_dense_14198, ___D_reached_14135_new_14158_to_sparse_14206)
                            ___D_reached_14135_new_14158_size_14205 = glam_release!(___D_reached_14135_new_14158_size_14205, glam_args)
                            ___D_reached_14135_new_14158_stored_14204 = glam_release!(___D_reached_14135_new_14158_stored_14204, glam_args)
                            if ___D_reached_14135_new_14158_to_sparse_14206[]
                                ___D_reached_14135_new_14158_to_sparse_14206 = glam_release!(___D_reached_14135_new_14158_to_sparse_14206, glam_args)
                                ___D_reached_14135_new_14158_alt_14185 = glam_release!(___D_reached_14135_new_14158_alt_14185, glam_args)
                                ___D_reached_14135_new_14158_alt_14185 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_reached_14135_new_14158, 0), ))
                                (___D_reached_14135_new_14158_alt_14185, ___D_reached_14135_new_14158_use_dense_14198, __D_bucket_14122_prev_14150, __D_reached_14135_new_14158, __active_14151_alt_14173, _G_stored_14193, _G_stored_14202, _active_14151, _bucket_14131, _delta_14120, _hi_14134, _lo_14133, _start_14121, D, G, ) = kernel_08148579a08a43019b1a4bf2741b43fa(__D_reached_14135_new_14158, ___D_reached_14135_new_14158_use_dense_14198, __D_bucket_14122_prev_14150, __active_14151_alt_14173, _G_stored_14193, _G_stored_14202, _active_14151, _bucket_14131, _delta_14120, _hi_14134, _lo_14133, _start_14121, D, G, ___D_reached_14135_new_14158_alt_14185, finch_size(__D_reached_14135_new_14158, 0))
                            else
                                ___D_reached_14135_new_14158_to_sparse_14206 = glam_release!(___D_reached_14135_new_14158_to_sparse_14206, glam_args)
                            end
                        else
                            ___D_reached_14135_new_14158_alt_14185 = glam_release!(___D_reached_14135_new_14158_alt_14185, glam_args)
                            ___D_reached_14135_new_14158_alt_14185 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(G, 1), ))
                            (___D_reached_14135_new_14158_alt_14185, ___D_reached_14135_new_14158_use_dense_14198, __D_bucket_14122_prev_14150, __D_reached_14135_new_14158, __active_14151_alt_14173, _G_stored_14193, _G_stored_14202, _active_14151, _bucket_14131, _delta_14120, _hi_14134, _lo_14133, _start_14121, D, G, ) = kernel_5bcfa2d58a1c48a1a5e18490810e6876(__active_14151_alt_14173, G, ___D_reached_14135_new_14158_use_dense_14198, __D_bucket_14122_prev_14150, __D_reached_14135_new_14158, _G_stored_14193, _G_stored_14202, _active_14151, _bucket_14131, _delta_14120, _hi_14134, _lo_14133, _start_14121, D, ___D_reached_14135_new_14158_alt_14185, finch_size(__active_14151_alt_14173, 0), finch_size(G, 1))
                        end
                        ___D_reached_14135_new_14158_in_dense_14187 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (___D_reached_14135_new_14158_alt_14185, ___D_reached_14135_new_14158_in_dense_14187, __D_bucket_14122_prev_14150, __D_reached_14135_new_14158, __active_14151_alt_14173, _G_stored_14193, _G_stored_14202, _active_14151, _bucket_14131, _delta_14120, _hi_14134, _lo_14133, _start_14121, D, G, ) = kernel_449fb5a555834051a3355f30d88a8e39(___D_reached_14135_new_14158_use_dense_14198, ___D_reached_14135_new_14158_alt_14185, __D_bucket_14122_prev_14150, __D_reached_14135_new_14158, __active_14151_alt_14173, _G_stored_14193, _G_stored_14202, _active_14151, _bucket_14131, _delta_14120, _hi_14134, _lo_14133, _start_14121, D, G, ___D_reached_14135_new_14158_in_dense_14187)
                        ___D_reached_14135_new_14158_use_dense_14198 = glam_release!(___D_reached_14135_new_14158_use_dense_14198, glam_args)
                    end
                    if ___D_reached_14135_new_14158_in_dense_14187[]
                        (___D_reached_14135_new_14158_alt_14185, ___D_reached_14135_new_14158_in_dense_14187, __D_bucket_14122_prev_14150, __D_reached_14135_new_14158, __active_14151_alt_14173, _G_stored_14193, _G_stored_14202, _active_14151, _bucket_14131, _delta_14120, _hi_14134, _lo_14133, _start_14121, D, G, ) = kernel_c95b69f175a248ca8e0c9a1cf0e3518e(D, __D_reached_14135_new_14158, ___D_reached_14135_new_14158_alt_14185, ___D_reached_14135_new_14158_in_dense_14187, __D_bucket_14122_prev_14150, __active_14151_alt_14173, _G_stored_14193, _G_stored_14202, _active_14151, _bucket_14131, _delta_14120, _hi_14134, _lo_14133, _start_14121, G, finch_size(D, 0))
                        __active_14151_size_14178 = glam_size(_active_14151, 0)
                        ___D_reached_14135_new_14158_stored_14179 = glam_nnz(__D_reached_14135_new_14158, ___D_reached_14135_new_14158_nnz_count_14188, 0)
                        __active_14151_est_14180 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __active_14151_use_dense_14177 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (___D_reached_14135_new_14158_alt_14185, ___D_reached_14135_new_14158_in_dense_14187, __D_bucket_14122_prev_14150, __D_reached_14135_new_14158, __active_14151_alt_14173, __active_14151_use_dense_14177, _G_stored_14193, _G_stored_14202, _active_14151, _bucket_14131, _delta_14120, _hi_14134, _lo_14133, _start_14121, D, G, ) = kernel_1fae0854447c4beb90aae0e133939b68(___D_reached_14135_new_14158_stored_14179, __active_14151_size_14178, ___D_reached_14135_new_14158_alt_14185, ___D_reached_14135_new_14158_in_dense_14187, __D_bucket_14122_prev_14150, __D_reached_14135_new_14158, __active_14151_alt_14173, _G_stored_14193, _G_stored_14202, _active_14151, _bucket_14131, _delta_14120, _hi_14134, _lo_14133, _start_14121, D, G, __active_14151_est_14180, __active_14151_use_dense_14177)
                        ___D_reached_14135_new_14158_stored_14179 = glam_release!(___D_reached_14135_new_14158_stored_14179, glam_args)
                        __active_14151_est_14180 = glam_release!(__active_14151_est_14180, glam_args)
                        __active_14151_size_14178 = glam_release!(__active_14151_size_14178, glam_args)
                        if __active_14151_use_dense_14177[]
                            __active_14151_nnz_count_14176 = glam_release!(__active_14151_nnz_count_14176, glam_args)
                            _active_14151 = glam_release!(_active_14151, glam_args)
                            _active_14151 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__D_reached_14135_new_14158, 0), ))
                            __active_14151_nnz_count_14176 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                            __lo_14133_local_15220 = Finch.Scalar{0.0, Float64}(0.0)
                            __hi_14134_local_15223 = Finch.Scalar{0.0, Float64}(0.0)
                            ___active_14151_nnz_count_14176_local_15226 = Finch.Scalar{0, Int64}(0)
                            (___D_reached_14135_new_14158_alt_14185, ___D_reached_14135_new_14158_in_dense_14187, __D_bucket_14122_prev_14150, __D_reached_14135_new_14158, __active_14151_alt_14173, _G_stored_14193, _G_stored_14202, _active_14151, _bucket_14131, _delta_14120, _hi_14134, _lo_14133, _start_14121, D, G, __active_14151_nnz_count_14176, ) = kernel_62e2122078734a2fb7466b79ae43f5d2(__D_reached_14135_new_14158, __D_bucket_14122_prev_14150, D, _lo_14133, _hi_14134, ___D_reached_14135_new_14158_alt_14185, ___D_reached_14135_new_14158_in_dense_14187, __active_14151_alt_14173, _G_stored_14193, _G_stored_14202, _bucket_14131, _delta_14120, _start_14121, G, _active_14151, __active_14151_nnz_count_14176, __lo_14133_local_15220, __hi_14134_local_15223, ___active_14151_nnz_count_14176_local_15226, finch_size(__D_reached_14135_new_14158, 0))
                            ___active_14151_nnz_count_14176_local_15226 = glam_release!(___active_14151_nnz_count_14176_local_15226, glam_args)
                            __active_14151_use_dense_14177 = glam_release!(__active_14151_use_dense_14177, glam_args)
                            __hi_14134_local_15223 = glam_release!(__hi_14134_local_15223, glam_args)
                            __lo_14133_local_15220 = glam_release!(__lo_14133_local_15220, glam_args)
                            __active_14151_stored_14181 = glam_nnz(_active_14151, __active_14151_nnz_count_14176, 0)
                            __active_14151_size_14182 = glam_size(_active_14151, 0)
                            __active_14151_use_dense_14177 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            __active_14151_to_sparse_14183 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            (___D_reached_14135_new_14158_alt_14185, ___D_reached_14135_new_14158_in_dense_14187, __D_bucket_14122_prev_14150, __D_reached_14135_new_14158, __active_14151_alt_14173, __active_14151_to_sparse_14183, __active_14151_use_dense_14177, _G_stored_14193, _G_stored_14202, _active_14151, _bucket_14131, _delta_14120, _hi_14134, _lo_14133, _start_14121, D, G, ) = kernel_d64131dfa77d4470957d10f1751118a7(__active_14151_stored_14181, __active_14151_size_14182, ___D_reached_14135_new_14158_alt_14185, ___D_reached_14135_new_14158_in_dense_14187, __D_bucket_14122_prev_14150, __D_reached_14135_new_14158, __active_14151_alt_14173, _G_stored_14193, _G_stored_14202, _active_14151, _bucket_14131, _delta_14120, _hi_14134, _lo_14133, _start_14121, D, G, __active_14151_use_dense_14177, __active_14151_to_sparse_14183)
                            __active_14151_size_14182 = glam_release!(__active_14151_size_14182, glam_args)
                            __active_14151_stored_14181 = glam_release!(__active_14151_stored_14181, glam_args)
                            if __active_14151_to_sparse_14183[]
                                __active_14151_to_sparse_14183 = glam_release!(__active_14151_to_sparse_14183, glam_args)
                                __active_14151_alt_14173 = glam_release!(__active_14151_alt_14173, glam_args)
                                __active_14151_alt_14173 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_14151, 0), ))
                                (___D_reached_14135_new_14158_alt_14185, ___D_reached_14135_new_14158_in_dense_14187, __D_bucket_14122_prev_14150, __D_reached_14135_new_14158, __active_14151_alt_14173, __active_14151_use_dense_14177, _G_stored_14193, _G_stored_14202, _active_14151, _bucket_14131, _delta_14120, _hi_14134, _lo_14133, _start_14121, D, G, ) = kernel_d958fe0ce859497e9d45f78f3952048b(_active_14151, ___D_reached_14135_new_14158_alt_14185, ___D_reached_14135_new_14158_in_dense_14187, __D_bucket_14122_prev_14150, __D_reached_14135_new_14158, __active_14151_use_dense_14177, _G_stored_14193, _G_stored_14202, _bucket_14131, _delta_14120, _hi_14134, _lo_14133, _start_14121, D, G, __active_14151_alt_14173, finch_size(_active_14151, 0))
                            else
                                __active_14151_to_sparse_14183 = glam_release!(__active_14151_to_sparse_14183, glam_args)
                            end
                        else
                            __active_14151_alt_14173 = glam_release!(__active_14151_alt_14173, glam_args)
                            __active_14151_alt_14173 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_reached_14135_new_14158, 0), ))
                            __lo_14133_local_15270 = Finch.Scalar{0.0, Float64}(0.0)
                            __hi_14134_local_15273 = Finch.Scalar{0.0, Float64}(0.0)
                            (___D_reached_14135_new_14158_alt_14185, ___D_reached_14135_new_14158_in_dense_14187, __D_bucket_14122_prev_14150, __D_reached_14135_new_14158, __active_14151_alt_14173, __active_14151_use_dense_14177, _G_stored_14193, _G_stored_14202, _active_14151, _bucket_14131, _delta_14120, _hi_14134, _lo_14133, _start_14121, D, G, ) = kernel_0c93db9ea3214b3881da20e3ceb499d1(__D_reached_14135_new_14158, __D_bucket_14122_prev_14150, D, _lo_14133, _hi_14134, ___D_reached_14135_new_14158_alt_14185, ___D_reached_14135_new_14158_in_dense_14187, __active_14151_use_dense_14177, _G_stored_14193, _G_stored_14202, _active_14151, _bucket_14131, _delta_14120, _start_14121, G, __active_14151_alt_14173, __lo_14133_local_15270, __hi_14134_local_15273, finch_size(__D_reached_14135_new_14158, 0))
                            __hi_14134_local_15273 = glam_release!(__hi_14134_local_15273, glam_args)
                            __lo_14133_local_15270 = glam_release!(__lo_14133_local_15270, glam_args)
                        end
                    else
                        (___D_reached_14135_new_14158_alt_14185, ___D_reached_14135_new_14158_in_dense_14187, __D_bucket_14122_prev_14150, __D_reached_14135_new_14158, __active_14151_alt_14173, _G_stored_14193, _G_stored_14202, _active_14151, _bucket_14131, _delta_14120, _hi_14134, _lo_14133, _start_14121, D, G, ) = kernel_9c7a16087a5947378f44f64199e3846a(D, ___D_reached_14135_new_14158_alt_14185, ___D_reached_14135_new_14158_in_dense_14187, __D_bucket_14122_prev_14150, __D_reached_14135_new_14158, __active_14151_alt_14173, _G_stored_14193, _G_stored_14202, _active_14151, _bucket_14131, _delta_14120, _hi_14134, _lo_14133, _start_14121, G, finch_size(D, 0))
                        __active_14151_size_14178 = glam_size(_active_14151, 0)
                        ___D_reached_14135_new_14158_stored_14179 = glam_dimension_size(___D_reached_14135_new_14158_alt_14185, 0)
                        __active_14151_est_14180 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __active_14151_use_dense_14177 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (___D_reached_14135_new_14158_alt_14185, ___D_reached_14135_new_14158_in_dense_14187, __D_bucket_14122_prev_14150, __D_reached_14135_new_14158, __active_14151_alt_14173, __active_14151_use_dense_14177, _G_stored_14193, _G_stored_14202, _active_14151, _bucket_14131, _delta_14120, _hi_14134, _lo_14133, _start_14121, D, G, ) = kernel_1fae0854447c4beb90aae0e133939b68(___D_reached_14135_new_14158_stored_14179, __active_14151_size_14178, ___D_reached_14135_new_14158_alt_14185, ___D_reached_14135_new_14158_in_dense_14187, __D_bucket_14122_prev_14150, __D_reached_14135_new_14158, __active_14151_alt_14173, _G_stored_14193, _G_stored_14202, _active_14151, _bucket_14131, _delta_14120, _hi_14134, _lo_14133, _start_14121, D, G, __active_14151_est_14180, __active_14151_use_dense_14177)
                        ___D_reached_14135_new_14158_stored_14179 = glam_release!(___D_reached_14135_new_14158_stored_14179, glam_args)
                        __active_14151_est_14180 = glam_release!(__active_14151_est_14180, glam_args)
                        __active_14151_size_14178 = glam_release!(__active_14151_size_14178, glam_args)
                        if __active_14151_use_dense_14177[]
                            __active_14151_nnz_count_14176 = glam_release!(__active_14151_nnz_count_14176, glam_args)
                            _active_14151 = glam_release!(_active_14151, glam_args)
                            _active_14151 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(___D_reached_14135_new_14158_alt_14185, 0), ))
                            __active_14151_nnz_count_14176 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                            __lo_14133_local_15450 = Finch.Scalar{0.0, Float64}(0.0)
                            __hi_14134_local_15453 = Finch.Scalar{0.0, Float64}(0.0)
                            ___active_14151_nnz_count_14176_local_15456 = Finch.Scalar{0, Int64}(0)
                            (___D_reached_14135_new_14158_alt_14185, ___D_reached_14135_new_14158_in_dense_14187, __D_bucket_14122_prev_14150, __D_reached_14135_new_14158, __active_14151_alt_14173, _G_stored_14193, _G_stored_14202, _active_14151, _bucket_14131, _delta_14120, _hi_14134, _lo_14133, _start_14121, D, G, __active_14151_nnz_count_14176, ) = kernel_390436a0528643ad9d0e18c7096fc41e(___D_reached_14135_new_14158_alt_14185, __D_bucket_14122_prev_14150, D, _lo_14133, _hi_14134, ___D_reached_14135_new_14158_in_dense_14187, __D_reached_14135_new_14158, __active_14151_alt_14173, _G_stored_14193, _G_stored_14202, _bucket_14131, _delta_14120, _start_14121, G, _active_14151, __active_14151_nnz_count_14176, __lo_14133_local_15450, __hi_14134_local_15453, ___active_14151_nnz_count_14176_local_15456, finch_size(___D_reached_14135_new_14158_alt_14185, 0))
                            ___active_14151_nnz_count_14176_local_15456 = glam_release!(___active_14151_nnz_count_14176_local_15456, glam_args)
                            __active_14151_use_dense_14177 = glam_release!(__active_14151_use_dense_14177, glam_args)
                            __hi_14134_local_15453 = glam_release!(__hi_14134_local_15453, glam_args)
                            __lo_14133_local_15450 = glam_release!(__lo_14133_local_15450, glam_args)
                            __active_14151_stored_14181 = glam_nnz(_active_14151, __active_14151_nnz_count_14176, 0)
                            __active_14151_size_14182 = glam_size(_active_14151, 0)
                            __active_14151_use_dense_14177 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            __active_14151_to_sparse_14183 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            (___D_reached_14135_new_14158_alt_14185, ___D_reached_14135_new_14158_in_dense_14187, __D_bucket_14122_prev_14150, __D_reached_14135_new_14158, __active_14151_alt_14173, __active_14151_to_sparse_14183, __active_14151_use_dense_14177, _G_stored_14193, _G_stored_14202, _active_14151, _bucket_14131, _delta_14120, _hi_14134, _lo_14133, _start_14121, D, G, ) = kernel_d64131dfa77d4470957d10f1751118a7(__active_14151_stored_14181, __active_14151_size_14182, ___D_reached_14135_new_14158_alt_14185, ___D_reached_14135_new_14158_in_dense_14187, __D_bucket_14122_prev_14150, __D_reached_14135_new_14158, __active_14151_alt_14173, _G_stored_14193, _G_stored_14202, _active_14151, _bucket_14131, _delta_14120, _hi_14134, _lo_14133, _start_14121, D, G, __active_14151_use_dense_14177, __active_14151_to_sparse_14183)
                            __active_14151_size_14182 = glam_release!(__active_14151_size_14182, glam_args)
                            __active_14151_stored_14181 = glam_release!(__active_14151_stored_14181, glam_args)
                            if __active_14151_to_sparse_14183[]
                                __active_14151_to_sparse_14183 = glam_release!(__active_14151_to_sparse_14183, glam_args)
                                __active_14151_alt_14173 = glam_release!(__active_14151_alt_14173, glam_args)
                                __active_14151_alt_14173 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_14151, 0), ))
                                (___D_reached_14135_new_14158_alt_14185, ___D_reached_14135_new_14158_in_dense_14187, __D_bucket_14122_prev_14150, __D_reached_14135_new_14158, __active_14151_alt_14173, __active_14151_use_dense_14177, _G_stored_14193, _G_stored_14202, _active_14151, _bucket_14131, _delta_14120, _hi_14134, _lo_14133, _start_14121, D, G, ) = kernel_d958fe0ce859497e9d45f78f3952048b(_active_14151, ___D_reached_14135_new_14158_alt_14185, ___D_reached_14135_new_14158_in_dense_14187, __D_bucket_14122_prev_14150, __D_reached_14135_new_14158, __active_14151_use_dense_14177, _G_stored_14193, _G_stored_14202, _bucket_14131, _delta_14120, _hi_14134, _lo_14133, _start_14121, D, G, __active_14151_alt_14173, finch_size(_active_14151, 0))
                            else
                                __active_14151_to_sparse_14183 = glam_release!(__active_14151_to_sparse_14183, glam_args)
                            end
                        else
                            __active_14151_alt_14173 = glam_release!(__active_14151_alt_14173, glam_args)
                            __active_14151_alt_14173 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(___D_reached_14135_new_14158_alt_14185, 0), ))
                            __lo_14133_local_15500 = Finch.Scalar{0.0, Float64}(0.0)
                            __hi_14134_local_15503 = Finch.Scalar{0.0, Float64}(0.0)
                            (___D_reached_14135_new_14158_alt_14185, ___D_reached_14135_new_14158_in_dense_14187, __D_bucket_14122_prev_14150, __D_reached_14135_new_14158, __active_14151_alt_14173, __active_14151_use_dense_14177, _G_stored_14193, _G_stored_14202, _active_14151, _bucket_14131, _delta_14120, _hi_14134, _lo_14133, _start_14121, D, G, ) = kernel_abc533a1a5fb42ccbe0437dabe294cc5(___D_reached_14135_new_14158_alt_14185, __D_bucket_14122_prev_14150, D, _lo_14133, _hi_14134, ___D_reached_14135_new_14158_in_dense_14187, __D_reached_14135_new_14158, __active_14151_use_dense_14177, _G_stored_14193, _G_stored_14202, _active_14151, _bucket_14131, _delta_14120, _start_14121, G, __active_14151_alt_14173, __lo_14133_local_15500, __hi_14134_local_15503, finch_size(___D_reached_14135_new_14158_alt_14185, 0))
                            __hi_14134_local_15503 = glam_release!(__hi_14134_local_15503, glam_args)
                            __lo_14133_local_15500 = glam_release!(__lo_14133_local_15500, glam_args)
                        end
                    end
                    __active_14151_in_dense_14175 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (___D_reached_14135_new_14158_alt_14185, ___D_reached_14135_new_14158_in_dense_14187, __D_bucket_14122_prev_14150, __D_reached_14135_new_14158, __active_14151_alt_14173, __active_14151_in_dense_14175, __active_14151_use_dense_14177, _G_stored_14193, _G_stored_14202, _active_14151, _bucket_14131, _delta_14120, _hi_14134, _lo_14133, _start_14121, D, G, ) = kernel_890729c0f6474d219e8220e1d95fc015(__active_14151_use_dense_14177, ___D_reached_14135_new_14158_alt_14185, ___D_reached_14135_new_14158_in_dense_14187, __D_bucket_14122_prev_14150, __D_reached_14135_new_14158, __active_14151_alt_14173, _G_stored_14193, _G_stored_14202, _active_14151, _bucket_14131, _delta_14120, _hi_14134, _lo_14133, _start_14121, D, G, __active_14151_in_dense_14175)
                    if __active_14151_use_dense_14177[]
                        __active_14151_use_dense_14177 = glam_release!(__active_14151_use_dense_14177, glam_args)
                        _changed_14159 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __lo_14133_local_15637 = Finch.Scalar{0.0, Float64}(0.0)
                        __hi_14134_local_15640 = Finch.Scalar{0.0, Float64}(0.0)
                        __changed_14159_local_15643 = Finch.Scalar{false, Bool}(false)
                        (___D_reached_14135_new_14158_alt_14185, ___D_reached_14135_new_14158_in_dense_14187, __D_bucket_14122_prev_14150, __D_reached_14135_new_14158, __active_14151_alt_14173, __active_14151_in_dense_14175, _G_stored_14193, _G_stored_14202, _active_14151, _bucket_14131, _changed_14159, _delta_14120, _hi_14134, _lo_14133, _start_14121, D, G, ) = kernel_b03e650b4c63470f9d7544b80f259827(_active_14151, D, _lo_14133, _hi_14134, __D_bucket_14122_prev_14150, ___D_reached_14135_new_14158_alt_14185, ___D_reached_14135_new_14158_in_dense_14187, __D_reached_14135_new_14158, __active_14151_alt_14173, __active_14151_in_dense_14175, _G_stored_14193, _G_stored_14202, _bucket_14131, _delta_14120, _start_14121, G, _changed_14159, __lo_14133_local_15637, __hi_14134_local_15640, __changed_14159_local_15643, finch_size(_active_14151, 0))
                        __changed_14159_local_15643 = glam_release!(__changed_14159_local_15643, glam_args)
                        __hi_14134_local_15640 = glam_release!(__hi_14134_local_15640, glam_args)
                        __lo_14133_local_15637 = glam_release!(__lo_14133_local_15637, glam_args)
                    else
                        __active_14151_use_dense_14177 = glam_release!(__active_14151_use_dense_14177, glam_args)
                        _changed_14159 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __lo_14133_local_15690 = Finch.Scalar{0.0, Float64}(0.0)
                        __hi_14134_local_15693 = Finch.Scalar{0.0, Float64}(0.0)
                        __changed_14159_local_15696 = Finch.Scalar{false, Bool}(false)
                        (___D_reached_14135_new_14158_alt_14185, ___D_reached_14135_new_14158_in_dense_14187, __D_bucket_14122_prev_14150, __D_reached_14135_new_14158, __active_14151_alt_14173, __active_14151_in_dense_14175, _G_stored_14193, _G_stored_14202, _active_14151, _bucket_14131, _changed_14159, _delta_14120, _hi_14134, _lo_14133, _start_14121, D, G, ) = kernel_1922a0f035c64a669a2195471605d4d5(__active_14151_alt_14173, D, _lo_14133, _hi_14134, __D_bucket_14122_prev_14150, ___D_reached_14135_new_14158_alt_14185, ___D_reached_14135_new_14158_in_dense_14187, __D_reached_14135_new_14158, __active_14151_in_dense_14175, _G_stored_14193, _G_stored_14202, _active_14151, _bucket_14131, _delta_14120, _start_14121, G, _changed_14159, __lo_14133_local_15690, __hi_14134_local_15693, __changed_14159_local_15696, finch_size(__active_14151_alt_14173, 0))
                        __changed_14159_local_15696 = glam_release!(__changed_14159_local_15696, glam_args)
                        __hi_14134_local_15693 = glam_release!(__hi_14134_local_15693, glam_args)
                        __lo_14133_local_15690 = glam_release!(__lo_14133_local_15690, glam_args)
                    end
                end
                _changed_14159 = glam_release!(_changed_14159, glam_args)
                __active_14151_in_alt_14184 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (___D_reached_14135_new_14158_alt_14185, ___D_reached_14135_new_14158_in_dense_14187, __D_reached_14135_new_14158, __active_14151_alt_14173, __active_14151_in_alt_14184, _G_stored_14193, _G_stored_14202, _bucket_14131, _delta_14120, _start_14121, D, G, ) = kernel_5033e81d32ae4a2fa9c3bbe9d4d12901(__active_14151_in_dense_14175, ___D_reached_14135_new_14158_alt_14185, ___D_reached_14135_new_14158_in_dense_14187, __D_reached_14135_new_14158, __active_14151_alt_14173, _G_stored_14193, _G_stored_14202, _bucket_14131, _delta_14120, _start_14121, D, G, __active_14151_in_alt_14184)
                __D_bucket_14122_prev_14150 = glam_release!(__D_bucket_14122_prev_14150, glam_args)
                __active_14151_in_dense_14175 = glam_release!(__active_14151_in_dense_14175, glam_args)
                __active_14151_nnz_count_14176 = glam_release!(__active_14151_nnz_count_14176, glam_args)
                _active_14151 = glam_release!(_active_14151, glam_args)
                _hi_14134 = glam_release!(_hi_14134, glam_args)
                _lo_14133 = glam_release!(_lo_14133, glam_args)
                if __active_14151_in_alt_14184[]
                    __active_14151_in_alt_14184 = glam_release!(__active_14151_in_alt_14184, glam_args)
                else
                    __active_14151_in_alt_14184 = glam_release!(__active_14151_in_alt_14184, glam_args)
                end
                ___D_reached_14135_new_14158_in_alt_14207 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (___D_reached_14135_new_14158_alt_14185, ___D_reached_14135_new_14158_in_alt_14207, __D_reached_14135_new_14158, __active_14151_alt_14173, _G_stored_14193, _G_stored_14202, _bucket_14131, _delta_14120, _start_14121, D, G, ) = kernel_2ab327736ef14f2488f0eb038c5b73fa(___D_reached_14135_new_14158_in_dense_14187, ___D_reached_14135_new_14158_alt_14185, __D_reached_14135_new_14158, __active_14151_alt_14173, _G_stored_14193, _G_stored_14202, _bucket_14131, _delta_14120, _start_14121, D, G, ___D_reached_14135_new_14158_in_alt_14207)
                ___D_reached_14135_new_14158_in_dense_14187 = glam_release!(___D_reached_14135_new_14158_in_dense_14187, glam_args)
                if ___D_reached_14135_new_14158_in_alt_14207[]
                    ___D_reached_14135_new_14158_in_alt_14207 = glam_release!(___D_reached_14135_new_14158_in_alt_14207, glam_args)
                    ___D_reached_14135_new_14158_nnz_count_14188 = glam_release!(___D_reached_14135_new_14158_nnz_count_14188, glam_args)
                    __D_reached_14135_new_14158 = glam_release!(__D_reached_14135_new_14158, glam_args)
                    __D_reached_14135_new_14158 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(___D_reached_14135_new_14158_alt_14185, 0), ))
                    ___D_reached_14135_new_14158_nnz_count_14188 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    ____D_reached_14135_new_14158_nnz_count_14188_local_15758 = Finch.Scalar{0, Int64}(0)
                    (___D_reached_14135_new_14158_alt_14185, __D_reached_14135_new_14158, __active_14151_alt_14173, _G_stored_14193, _G_stored_14202, _bucket_14131, _delta_14120, _start_14121, D, G, ___D_reached_14135_new_14158_nnz_count_14188, ) = kernel_f4f66d8b2bea45d499aac921aceeb938(___D_reached_14135_new_14158_alt_14185, __active_14151_alt_14173, _G_stored_14193, _G_stored_14202, _bucket_14131, _delta_14120, _start_14121, D, G, __D_reached_14135_new_14158, ___D_reached_14135_new_14158_nnz_count_14188, ____D_reached_14135_new_14158_nnz_count_14188_local_15758, finch_size(___D_reached_14135_new_14158_alt_14185, 0))
                    ____D_reached_14135_new_14158_nnz_count_14188_local_15758 = glam_release!(____D_reached_14135_new_14158_nnz_count_14188_local_15758, glam_args)
                else
                    ___D_reached_14135_new_14158_in_alt_14207 = glam_release!(___D_reached_14135_new_14158_in_alt_14207, glam_args)
                end
                _remaining_14132 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                _condition_14137 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                __bucket_14131_local_15792 = Finch.Scalar{0, Int64}(0)
                __start_14121_local_15795 = Finch.Scalar{Inf, Float64}(Inf)
                __delta_14120_local_15798 = Finch.Scalar{0.0, Float64}(0.0)
                __remaining_14132_local_15801 = Finch.Scalar{0, Int64}(0)
                (___D_reached_14135_new_14158_alt_14185, __D_reached_14135_new_14158, __active_14151_alt_14173, _G_stored_14193, _G_stored_14202, _bucket_14131, _condition_14137, _delta_14120, _start_14121, D, G, ) = kernel_16e988aa316941d4a4e65fc5ccb5a563(_bucket_14131, D, _start_14121, _delta_14120, ___D_reached_14135_new_14158_alt_14185, __D_reached_14135_new_14158, __active_14151_alt_14173, _G_stored_14193, _G_stored_14202, G, _remaining_14132, _condition_14137, __bucket_14131_local_15792, __start_14121_local_15795, __delta_14120_local_15798, __remaining_14132_local_15801, finch_size(D, 0))
                __bucket_14131_local_15792 = glam_release!(__bucket_14131_local_15792, glam_args)
                __delta_14120_local_15798 = glam_release!(__delta_14120_local_15798, glam_args)
                __remaining_14132_local_15801 = glam_release!(__remaining_14132_local_15801, glam_args)
                __start_14121_local_15795 = glam_release!(__start_14121_local_15795, glam_args)
                _remaining_14132 = glam_release!(_remaining_14132, glam_args)
            end
            _condition_14137 = glam_release!(_condition_14137, glam_args)
            ___D_reached_14135_new_14158_alt_14185 = glam_release!(___D_reached_14135_new_14158_alt_14185, glam_args)
            ___D_reached_14135_new_14158_nnz_count_14188 = glam_release!(___D_reached_14135_new_14158_nnz_count_14188, glam_args)
            __D_reached_14135_new_14158 = glam_release!(__D_reached_14135_new_14158, glam_args)
            __active_14151_alt_14173 = glam_release!(__active_14151_alt_14173, glam_args)
            _G_stored_14193 = glam_release!(_G_stored_14193, glam_args)
            _G_stored_14202 = glam_release!(_G_stored_14202, glam_args)
            _bucket_14131 = glam_release!(_bucket_14131, glam_args)
            _delta_14120 = glam_release!(_delta_14120, glam_args)
            _start_14121 = glam_release!(_start_14121, glam_args)
        else
            _condition_14147 = glam_release!(_condition_14147, glam_args)
            _G_L_14124 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            _G_H_14127 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            __delta_14120_local_14394 = Finch.Scalar{0.0, Float64}(0.0)
            (_D_bucket_14122, _G_H_14127, _G_L_14124, _delta_14120, _init_arg_14123, _start_14121, D, ) = kernel_c744fbcebdf84c869bfd2771e91610df(_delta_14120, G, _D_bucket_14122, _init_arg_14123, _start_14121, D, _G_L_14124, _G_H_14127, __delta_14120_local_14394, finch_size(G, 0), finch_size(G, 1))
            __delta_14120_local_14394 = glam_release!(__delta_14120_local_14394, glam_args)
            _D_reached_14142 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_14123[]))), Int(_init_arg_14123[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_14123[])), Finch.PlusOneVector(Int64[])))
            _init_arg_14123 = glam_release!(_init_arg_14123, glam_args)
            _bucket_14138 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _remaining_14139 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _condition_14146 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (_D_bucket_14122, _D_reached_14142, _G_H_14127, _G_L_14124, _bucket_14138, _condition_14146, _delta_14120, _start_14121, D, ) = kernel_37c18bad745b44fb90787829854bfe0c(_D_bucket_14122, _D_reached_14142, _G_H_14127, _G_L_14124, _delta_14120, _start_14121, D, _bucket_14138, _remaining_14139, _condition_14146)
            _remaining_14139 = glam_release!(_remaining_14139, glam_args)
            _init_arg_14165 = glam_size(_D_bucket_14122, 0)
            _D_bucket_14122 = glam_release!(_D_bucket_14122, glam_args)
            _active_14153 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_14165[]))), Int(_init_arg_14165[])))
            _init_arg_14165 = glam_release!(_init_arg_14165, glam_args)
            __active_14153_nnz_count_14211 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
            __active_14153_nnz_count_14211 = glam_release!(__active_14153_nnz_count_14211, glam_args)
            _init_arg_14167 = glam_size(_D_reached_14142, 0)
            _D_reached_14142 = glam_release!(_D_reached_14142, glam_args)
            __D_reached_14142_new_14163 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_14167[]))), Int(_init_arg_14167[])))
            _init_arg_14167 = glam_release!(_init_arg_14167, glam_args)
            ___D_reached_14142_new_14163_nnz_count_14223 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
            _init_arg_14209 = glam_size(_active_14153, 0)
            _active_14153 = glam_release!(_active_14153, glam_args)
            __active_14153_alt_14208 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_14209[]))), Int(_init_arg_14209[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_14209[])), Finch.PlusOneVector(Int64[])))
            _init_arg_14209 = glam_release!(_init_arg_14209, glam_args)
            _init_arg_14221 = glam_size(__D_reached_14142_new_14163, 0)
            ___D_reached_14142_new_14163_alt_14220 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_14221[]))), Int(_init_arg_14221[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_14221[])), Finch.PlusOneVector(Int64[])))
            _init_arg_14221 = glam_release!(_init_arg_14221, glam_args)
            __G_L_14124_stored_14228 = glam_dimension_size(_G_L_14124, 1)
            __G_L_14124_stored_14237 = glam_dimension_size(_G_L_14124, 1)
            while _condition_14146[]
                _condition_14146 = glam_release!(_condition_14146, glam_args)
                _lo_14140 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _hi_14141 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _active_14153 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                __D_bucket_14122_prev_14152 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                _changed_14164 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                __active_14153_in_dense_14210 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___D_reached_14142_new_14163_in_dense_14222 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                __active_14153_nnz_count_14211 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                __lo_14140_local_15881 = Finch.Scalar{0.0, Float64}(0.0)
                __hi_14141_local_15884 = Finch.Scalar{0.0, Float64}(0.0)
                ___active_14153_nnz_count_14211_local_15887 = Finch.Scalar{0, Int64}(0)
                (___D_reached_14142_new_14163_alt_14220, ___D_reached_14142_new_14163_in_dense_14222, __D_bucket_14122_prev_14152, __D_reached_14142_new_14163, __G_L_14124_stored_14228, __G_L_14124_stored_14237, __active_14153_alt_14208, __active_14153_in_dense_14210, _G_H_14127, _G_L_14124, _active_14153, _bucket_14138, _changed_14164, _delta_14120, _hi_14141, _lo_14140, _start_14121, D, __active_14153_nnz_count_14211, ) = kernel_1179767ff0e441fcb2daba347a6f86ba(_start_14121, _bucket_14138, _delta_14120, D, ___D_reached_14142_new_14163_alt_14220, __D_reached_14142_new_14163, __G_L_14124_stored_14228, __G_L_14124_stored_14237, __active_14153_alt_14208, _G_H_14127, _G_L_14124, _lo_14140, _hi_14141, _active_14153, __D_bucket_14122_prev_14152, _changed_14164, __active_14153_in_dense_14210, ___D_reached_14142_new_14163_in_dense_14222, __active_14153_nnz_count_14211, __lo_14140_local_15881, __hi_14141_local_15884, ___active_14153_nnz_count_14211_local_15887, finch_size(D, 0))
                ___active_14153_nnz_count_14211_local_15887 = glam_release!(___active_14153_nnz_count_14211_local_15887, glam_args)
                __hi_14141_local_15884 = glam_release!(__hi_14141_local_15884, glam_args)
                __lo_14140_local_15881 = glam_release!(__lo_14140_local_15881, glam_args)
                while _changed_14164[]
                    _changed_14164 = glam_release!(_changed_14164, glam_args)
                    ___D_reached_14142_new_14163_in_dense_14222 = glam_release!(___D_reached_14142_new_14163_in_dense_14222, glam_args)
                    if __active_14153_in_dense_14210[]
                        __active_14153_in_dense_14210 = glam_release!(__active_14153_in_dense_14210, glam_args)
                        ___D_reached_14142_new_14163_size_14225 = glam_size(__D_reached_14142_new_14163, 0)
                        __active_14153_stored_14226 = glam_nnz(_active_14153, __active_14153_nnz_count_14211, 0)
                        __G_L_14124_size_14227 = glam_size(_G_L_14124, 0)
                        ___D_reached_14142_new_14163_est_14229 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        ___D_reached_14142_new_14163_use_dense_14224 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (___D_reached_14142_new_14163_alt_14220, ___D_reached_14142_new_14163_use_dense_14224, __D_bucket_14122_prev_14152, __D_reached_14142_new_14163, __G_L_14124_stored_14228, __G_L_14124_stored_14237, __active_14153_alt_14208, _G_H_14127, _G_L_14124, _active_14153, _bucket_14138, _delta_14120, _hi_14141, _lo_14140, _start_14121, D, ) = kernel_cb6d441343ae4c54ab83b210fdab53ca(__active_14153_stored_14226, __G_L_14124_size_14227, __G_L_14124_stored_14228, ___D_reached_14142_new_14163_size_14225, ___D_reached_14142_new_14163_alt_14220, __D_bucket_14122_prev_14152, __D_reached_14142_new_14163, __G_L_14124_stored_14237, __active_14153_alt_14208, _G_H_14127, _G_L_14124, _active_14153, _bucket_14138, _delta_14120, _hi_14141, _lo_14140, _start_14121, D, ___D_reached_14142_new_14163_est_14229, ___D_reached_14142_new_14163_use_dense_14224)
                        ___D_reached_14142_new_14163_est_14229 = glam_release!(___D_reached_14142_new_14163_est_14229, glam_args)
                        ___D_reached_14142_new_14163_size_14225 = glam_release!(___D_reached_14142_new_14163_size_14225, glam_args)
                        __G_L_14124_size_14227 = glam_release!(__G_L_14124_size_14227, glam_args)
                        __active_14153_stored_14226 = glam_release!(__active_14153_stored_14226, glam_args)
                        if ___D_reached_14142_new_14163_use_dense_14224[]
                            ___D_reached_14142_new_14163_nnz_count_14223 = glam_release!(___D_reached_14142_new_14163_nnz_count_14223, glam_args)
                            __D_reached_14142_new_14163 = glam_release!(__D_reached_14142_new_14163, glam_args)
                            __D_reached_14142_new_14163 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_G_L_14124, 1), ))
                            ___D_reached_14142_new_14163_nnz_count_14223 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                            ____D_reached_14142_new_14163_nnz_count_14223_local_16025 = Finch.Scalar{0, Int64}(0)
                            (___D_reached_14142_new_14163_alt_14220, __D_bucket_14122_prev_14152, __D_reached_14142_new_14163, __G_L_14124_stored_14228, __G_L_14124_stored_14237, __active_14153_alt_14208, _G_H_14127, _G_L_14124, _active_14153, _bucket_14138, _delta_14120, _hi_14141, _lo_14140, _start_14121, D, ___D_reached_14142_new_14163_nnz_count_14223, ) = kernel_cc83eb0ee2cb423e9f63b1491f6deaf4(_active_14153, _G_L_14124, ___D_reached_14142_new_14163_alt_14220, __D_bucket_14122_prev_14152, __G_L_14124_stored_14228, __G_L_14124_stored_14237, __active_14153_alt_14208, _G_H_14127, _bucket_14138, _delta_14120, _hi_14141, _lo_14140, _start_14121, D, __D_reached_14142_new_14163, ___D_reached_14142_new_14163_nnz_count_14223, ____D_reached_14142_new_14163_nnz_count_14223_local_16025, finch_size(_active_14153, 0), finch_size(_G_L_14124, 1))
                            ____D_reached_14142_new_14163_nnz_count_14223_local_16025 = glam_release!(____D_reached_14142_new_14163_nnz_count_14223_local_16025, glam_args)
                            ___D_reached_14142_new_14163_use_dense_14224 = glam_release!(___D_reached_14142_new_14163_use_dense_14224, glam_args)
                            ___D_reached_14142_new_14163_stored_14230 = glam_nnz(__D_reached_14142_new_14163, ___D_reached_14142_new_14163_nnz_count_14223, 0)
                            ___D_reached_14142_new_14163_size_14231 = glam_size(__D_reached_14142_new_14163, 0)
                            ___D_reached_14142_new_14163_use_dense_14224 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            ___D_reached_14142_new_14163_to_sparse_14232 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            (___D_reached_14142_new_14163_alt_14220, ___D_reached_14142_new_14163_to_sparse_14232, ___D_reached_14142_new_14163_use_dense_14224, __D_bucket_14122_prev_14152, __D_reached_14142_new_14163, __G_L_14124_stored_14228, __G_L_14124_stored_14237, __active_14153_alt_14208, _G_H_14127, _G_L_14124, _active_14153, _bucket_14138, _delta_14120, _hi_14141, _lo_14140, _start_14121, D, ) = kernel_cb5d212171f244619e571a54884e21f7(___D_reached_14142_new_14163_stored_14230, ___D_reached_14142_new_14163_size_14231, ___D_reached_14142_new_14163_alt_14220, __D_bucket_14122_prev_14152, __D_reached_14142_new_14163, __G_L_14124_stored_14228, __G_L_14124_stored_14237, __active_14153_alt_14208, _G_H_14127, _G_L_14124, _active_14153, _bucket_14138, _delta_14120, _hi_14141, _lo_14140, _start_14121, D, ___D_reached_14142_new_14163_use_dense_14224, ___D_reached_14142_new_14163_to_sparse_14232)
                            ___D_reached_14142_new_14163_size_14231 = glam_release!(___D_reached_14142_new_14163_size_14231, glam_args)
                            ___D_reached_14142_new_14163_stored_14230 = glam_release!(___D_reached_14142_new_14163_stored_14230, glam_args)
                            if ___D_reached_14142_new_14163_to_sparse_14232[]
                                ___D_reached_14142_new_14163_to_sparse_14232 = glam_release!(___D_reached_14142_new_14163_to_sparse_14232, glam_args)
                                ___D_reached_14142_new_14163_alt_14220 = glam_release!(___D_reached_14142_new_14163_alt_14220, glam_args)
                                ___D_reached_14142_new_14163_alt_14220 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_reached_14142_new_14163, 0), ))
                                (___D_reached_14142_new_14163_alt_14220, ___D_reached_14142_new_14163_use_dense_14224, __D_bucket_14122_prev_14152, __D_reached_14142_new_14163, __G_L_14124_stored_14228, __G_L_14124_stored_14237, __active_14153_alt_14208, _G_H_14127, _G_L_14124, _active_14153, _bucket_14138, _delta_14120, _hi_14141, _lo_14140, _start_14121, D, ) = kernel_47a88e02e056491893bb7f3dff9fbd48(__D_reached_14142_new_14163, ___D_reached_14142_new_14163_use_dense_14224, __D_bucket_14122_prev_14152, __G_L_14124_stored_14228, __G_L_14124_stored_14237, __active_14153_alt_14208, _G_H_14127, _G_L_14124, _active_14153, _bucket_14138, _delta_14120, _hi_14141, _lo_14140, _start_14121, D, ___D_reached_14142_new_14163_alt_14220, finch_size(__D_reached_14142_new_14163, 0))
                            else
                                ___D_reached_14142_new_14163_to_sparse_14232 = glam_release!(___D_reached_14142_new_14163_to_sparse_14232, glam_args)
                            end
                        else
                            ___D_reached_14142_new_14163_alt_14220 = glam_release!(___D_reached_14142_new_14163_alt_14220, glam_args)
                            ___D_reached_14142_new_14163_alt_14220 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_L_14124, 1), ))
                            (___D_reached_14142_new_14163_alt_14220, ___D_reached_14142_new_14163_use_dense_14224, __D_bucket_14122_prev_14152, __D_reached_14142_new_14163, __G_L_14124_stored_14228, __G_L_14124_stored_14237, __active_14153_alt_14208, _G_H_14127, _G_L_14124, _active_14153, _bucket_14138, _delta_14120, _hi_14141, _lo_14140, _start_14121, D, ) = kernel_822e7de2f72145768487c4f2b86b5ab4(_active_14153, _G_L_14124, ___D_reached_14142_new_14163_use_dense_14224, __D_bucket_14122_prev_14152, __D_reached_14142_new_14163, __G_L_14124_stored_14228, __G_L_14124_stored_14237, __active_14153_alt_14208, _G_H_14127, _bucket_14138, _delta_14120, _hi_14141, _lo_14140, _start_14121, D, ___D_reached_14142_new_14163_alt_14220, finch_size(_active_14153, 0), finch_size(_G_L_14124, 1))
                        end
                        ___D_reached_14142_new_14163_in_dense_14222 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (___D_reached_14142_new_14163_alt_14220, ___D_reached_14142_new_14163_in_dense_14222, __D_bucket_14122_prev_14152, __D_reached_14142_new_14163, __G_L_14124_stored_14228, __G_L_14124_stored_14237, __active_14153_alt_14208, _G_H_14127, _G_L_14124, _active_14153, _bucket_14138, _delta_14120, _hi_14141, _lo_14140, _start_14121, D, ) = kernel_0696a149b8a442eaa55a51ad00c497d4(___D_reached_14142_new_14163_use_dense_14224, ___D_reached_14142_new_14163_alt_14220, __D_bucket_14122_prev_14152, __D_reached_14142_new_14163, __G_L_14124_stored_14228, __G_L_14124_stored_14237, __active_14153_alt_14208, _G_H_14127, _G_L_14124, _active_14153, _bucket_14138, _delta_14120, _hi_14141, _lo_14140, _start_14121, D, ___D_reached_14142_new_14163_in_dense_14222)
                        ___D_reached_14142_new_14163_use_dense_14224 = glam_release!(___D_reached_14142_new_14163_use_dense_14224, glam_args)
                    else
                        __active_14153_in_dense_14210 = glam_release!(__active_14153_in_dense_14210, glam_args)
                        ___D_reached_14142_new_14163_size_14234 = glam_size(__D_reached_14142_new_14163, 0)
                        ___active_14153_alt_14208_stored_14235 = glam_dimension_size(__active_14153_alt_14208, 0)
                        __G_L_14124_size_14236 = glam_size(_G_L_14124, 0)
                        ___D_reached_14142_new_14163_est_14238 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        ___D_reached_14142_new_14163_use_dense_14233 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (___D_reached_14142_new_14163_alt_14220, ___D_reached_14142_new_14163_use_dense_14233, __D_bucket_14122_prev_14152, __D_reached_14142_new_14163, __G_L_14124_stored_14228, __G_L_14124_stored_14237, __active_14153_alt_14208, _G_H_14127, _G_L_14124, _active_14153, _bucket_14138, _delta_14120, _hi_14141, _lo_14140, _start_14121, D, ) = kernel_f5d45a726cd640309000c9683dd82bed(___active_14153_alt_14208_stored_14235, __G_L_14124_size_14236, __G_L_14124_stored_14237, ___D_reached_14142_new_14163_size_14234, ___D_reached_14142_new_14163_alt_14220, __D_bucket_14122_prev_14152, __D_reached_14142_new_14163, __G_L_14124_stored_14228, __active_14153_alt_14208, _G_H_14127, _G_L_14124, _active_14153, _bucket_14138, _delta_14120, _hi_14141, _lo_14140, _start_14121, D, ___D_reached_14142_new_14163_est_14238, ___D_reached_14142_new_14163_use_dense_14233)
                        ___D_reached_14142_new_14163_est_14238 = glam_release!(___D_reached_14142_new_14163_est_14238, glam_args)
                        ___D_reached_14142_new_14163_size_14234 = glam_release!(___D_reached_14142_new_14163_size_14234, glam_args)
                        ___active_14153_alt_14208_stored_14235 = glam_release!(___active_14153_alt_14208_stored_14235, glam_args)
                        __G_L_14124_size_14236 = glam_release!(__G_L_14124_size_14236, glam_args)
                        if ___D_reached_14142_new_14163_use_dense_14233[]
                            ___D_reached_14142_new_14163_nnz_count_14223 = glam_release!(___D_reached_14142_new_14163_nnz_count_14223, glam_args)
                            __D_reached_14142_new_14163 = glam_release!(__D_reached_14142_new_14163, glam_args)
                            __D_reached_14142_new_14163 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_G_L_14124, 1), ))
                            ___D_reached_14142_new_14163_nnz_count_14223 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                            ____D_reached_14142_new_14163_nnz_count_14223_local_16302 = Finch.Scalar{0, Int64}(0)
                            (___D_reached_14142_new_14163_alt_14220, __D_bucket_14122_prev_14152, __D_reached_14142_new_14163, __G_L_14124_stored_14228, __G_L_14124_stored_14237, __active_14153_alt_14208, _G_H_14127, _G_L_14124, _active_14153, _bucket_14138, _delta_14120, _hi_14141, _lo_14140, _start_14121, D, ___D_reached_14142_new_14163_nnz_count_14223, ) = kernel_871abe2638b04b45a0290466ed6304dc(__active_14153_alt_14208, _G_L_14124, ___D_reached_14142_new_14163_alt_14220, __D_bucket_14122_prev_14152, __G_L_14124_stored_14228, __G_L_14124_stored_14237, _G_H_14127, _active_14153, _bucket_14138, _delta_14120, _hi_14141, _lo_14140, _start_14121, D, __D_reached_14142_new_14163, ___D_reached_14142_new_14163_nnz_count_14223, ____D_reached_14142_new_14163_nnz_count_14223_local_16302, finch_size(__active_14153_alt_14208, 0), finch_size(_G_L_14124, 1))
                            ____D_reached_14142_new_14163_nnz_count_14223_local_16302 = glam_release!(____D_reached_14142_new_14163_nnz_count_14223_local_16302, glam_args)
                            ___D_reached_14142_new_14163_use_dense_14233 = glam_release!(___D_reached_14142_new_14163_use_dense_14233, glam_args)
                            ___D_reached_14142_new_14163_stored_14239 = glam_nnz(__D_reached_14142_new_14163, ___D_reached_14142_new_14163_nnz_count_14223, 0)
                            ___D_reached_14142_new_14163_size_14240 = glam_size(__D_reached_14142_new_14163, 0)
                            ___D_reached_14142_new_14163_use_dense_14233 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            ___D_reached_14142_new_14163_to_sparse_14241 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            (___D_reached_14142_new_14163_alt_14220, ___D_reached_14142_new_14163_to_sparse_14241, ___D_reached_14142_new_14163_use_dense_14233, __D_bucket_14122_prev_14152, __D_reached_14142_new_14163, __G_L_14124_stored_14228, __G_L_14124_stored_14237, __active_14153_alt_14208, _G_H_14127, _G_L_14124, _active_14153, _bucket_14138, _delta_14120, _hi_14141, _lo_14140, _start_14121, D, ) = kernel_cb5d212171f244619e571a54884e21f7(___D_reached_14142_new_14163_stored_14239, ___D_reached_14142_new_14163_size_14240, ___D_reached_14142_new_14163_alt_14220, __D_bucket_14122_prev_14152, __D_reached_14142_new_14163, __G_L_14124_stored_14228, __G_L_14124_stored_14237, __active_14153_alt_14208, _G_H_14127, _G_L_14124, _active_14153, _bucket_14138, _delta_14120, _hi_14141, _lo_14140, _start_14121, D, ___D_reached_14142_new_14163_use_dense_14233, ___D_reached_14142_new_14163_to_sparse_14241)
                            ___D_reached_14142_new_14163_size_14240 = glam_release!(___D_reached_14142_new_14163_size_14240, glam_args)
                            ___D_reached_14142_new_14163_stored_14239 = glam_release!(___D_reached_14142_new_14163_stored_14239, glam_args)
                            if ___D_reached_14142_new_14163_to_sparse_14241[]
                                ___D_reached_14142_new_14163_to_sparse_14241 = glam_release!(___D_reached_14142_new_14163_to_sparse_14241, glam_args)
                                ___D_reached_14142_new_14163_alt_14220 = glam_release!(___D_reached_14142_new_14163_alt_14220, glam_args)
                                ___D_reached_14142_new_14163_alt_14220 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_reached_14142_new_14163, 0), ))
                                (___D_reached_14142_new_14163_alt_14220, ___D_reached_14142_new_14163_use_dense_14233, __D_bucket_14122_prev_14152, __D_reached_14142_new_14163, __G_L_14124_stored_14228, __G_L_14124_stored_14237, __active_14153_alt_14208, _G_H_14127, _G_L_14124, _active_14153, _bucket_14138, _delta_14120, _hi_14141, _lo_14140, _start_14121, D, ) = kernel_47a88e02e056491893bb7f3dff9fbd48(__D_reached_14142_new_14163, ___D_reached_14142_new_14163_use_dense_14233, __D_bucket_14122_prev_14152, __G_L_14124_stored_14228, __G_L_14124_stored_14237, __active_14153_alt_14208, _G_H_14127, _G_L_14124, _active_14153, _bucket_14138, _delta_14120, _hi_14141, _lo_14140, _start_14121, D, ___D_reached_14142_new_14163_alt_14220, finch_size(__D_reached_14142_new_14163, 0))
                            else
                                ___D_reached_14142_new_14163_to_sparse_14241 = glam_release!(___D_reached_14142_new_14163_to_sparse_14241, glam_args)
                            end
                        else
                            ___D_reached_14142_new_14163_alt_14220 = glam_release!(___D_reached_14142_new_14163_alt_14220, glam_args)
                            ___D_reached_14142_new_14163_alt_14220 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_L_14124, 1), ))
                            (___D_reached_14142_new_14163_alt_14220, ___D_reached_14142_new_14163_use_dense_14233, __D_bucket_14122_prev_14152, __D_reached_14142_new_14163, __G_L_14124_stored_14228, __G_L_14124_stored_14237, __active_14153_alt_14208, _G_H_14127, _G_L_14124, _active_14153, _bucket_14138, _delta_14120, _hi_14141, _lo_14140, _start_14121, D, ) = kernel_12ceaccd929e4e84ac3343def7f9bcce(__active_14153_alt_14208, _G_L_14124, ___D_reached_14142_new_14163_use_dense_14233, __D_bucket_14122_prev_14152, __D_reached_14142_new_14163, __G_L_14124_stored_14228, __G_L_14124_stored_14237, _G_H_14127, _active_14153, _bucket_14138, _delta_14120, _hi_14141, _lo_14140, _start_14121, D, ___D_reached_14142_new_14163_alt_14220, finch_size(__active_14153_alt_14208, 0), finch_size(_G_L_14124, 1))
                        end
                        ___D_reached_14142_new_14163_in_dense_14222 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (___D_reached_14142_new_14163_alt_14220, ___D_reached_14142_new_14163_in_dense_14222, __D_bucket_14122_prev_14152, __D_reached_14142_new_14163, __G_L_14124_stored_14228, __G_L_14124_stored_14237, __active_14153_alt_14208, _G_H_14127, _G_L_14124, _active_14153, _bucket_14138, _delta_14120, _hi_14141, _lo_14140, _start_14121, D, ) = kernel_0696a149b8a442eaa55a51ad00c497d4(___D_reached_14142_new_14163_use_dense_14233, ___D_reached_14142_new_14163_alt_14220, __D_bucket_14122_prev_14152, __D_reached_14142_new_14163, __G_L_14124_stored_14228, __G_L_14124_stored_14237, __active_14153_alt_14208, _G_H_14127, _G_L_14124, _active_14153, _bucket_14138, _delta_14120, _hi_14141, _lo_14140, _start_14121, D, ___D_reached_14142_new_14163_in_dense_14222)
                        ___D_reached_14142_new_14163_use_dense_14233 = glam_release!(___D_reached_14142_new_14163_use_dense_14233, glam_args)
                    end
                    if ___D_reached_14142_new_14163_in_dense_14222[]
                        (___D_reached_14142_new_14163_alt_14220, ___D_reached_14142_new_14163_in_dense_14222, __D_bucket_14122_prev_14152, __D_reached_14142_new_14163, __G_L_14124_stored_14228, __G_L_14124_stored_14237, __active_14153_alt_14208, _G_H_14127, _G_L_14124, _active_14153, _bucket_14138, _delta_14120, _hi_14141, _lo_14140, _start_14121, D, ) = kernel_c76dd6cb6ccd459e8ed7b5d97d3269ff(D, __D_reached_14142_new_14163, ___D_reached_14142_new_14163_alt_14220, ___D_reached_14142_new_14163_in_dense_14222, __D_bucket_14122_prev_14152, __G_L_14124_stored_14228, __G_L_14124_stored_14237, __active_14153_alt_14208, _G_H_14127, _G_L_14124, _active_14153, _bucket_14138, _delta_14120, _hi_14141, _lo_14140, _start_14121, finch_size(D, 0))
                        __active_14153_size_14213 = glam_size(_active_14153, 0)
                        ___D_reached_14142_new_14163_stored_14214 = glam_nnz(__D_reached_14142_new_14163, ___D_reached_14142_new_14163_nnz_count_14223, 0)
                        __active_14153_est_14215 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __active_14153_use_dense_14212 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (___D_reached_14142_new_14163_alt_14220, ___D_reached_14142_new_14163_in_dense_14222, __D_bucket_14122_prev_14152, __D_reached_14142_new_14163, __G_L_14124_stored_14228, __G_L_14124_stored_14237, __active_14153_alt_14208, __active_14153_use_dense_14212, _G_H_14127, _G_L_14124, _active_14153, _bucket_14138, _delta_14120, _hi_14141, _lo_14140, _start_14121, D, ) = kernel_36066eb0c3f542d6810fee00b222b9e7(___D_reached_14142_new_14163_stored_14214, __active_14153_size_14213, ___D_reached_14142_new_14163_alt_14220, ___D_reached_14142_new_14163_in_dense_14222, __D_bucket_14122_prev_14152, __D_reached_14142_new_14163, __G_L_14124_stored_14228, __G_L_14124_stored_14237, __active_14153_alt_14208, _G_H_14127, _G_L_14124, _active_14153, _bucket_14138, _delta_14120, _hi_14141, _lo_14140, _start_14121, D, __active_14153_est_14215, __active_14153_use_dense_14212)
                        ___D_reached_14142_new_14163_stored_14214 = glam_release!(___D_reached_14142_new_14163_stored_14214, glam_args)
                        __active_14153_est_14215 = glam_release!(__active_14153_est_14215, glam_args)
                        __active_14153_size_14213 = glam_release!(__active_14153_size_14213, glam_args)
                        if __active_14153_use_dense_14212[]
                            __active_14153_nnz_count_14211 = glam_release!(__active_14153_nnz_count_14211, glam_args)
                            _active_14153 = glam_release!(_active_14153, glam_args)
                            _active_14153 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__D_reached_14142_new_14163, 0), ))
                            __active_14153_nnz_count_14211 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                            __lo_14140_local_16711 = Finch.Scalar{0.0, Float64}(0.0)
                            __hi_14141_local_16714 = Finch.Scalar{0.0, Float64}(0.0)
                            ___active_14153_nnz_count_14211_local_16717 = Finch.Scalar{0, Int64}(0)
                            (___D_reached_14142_new_14163_alt_14220, ___D_reached_14142_new_14163_in_dense_14222, __D_bucket_14122_prev_14152, __D_reached_14142_new_14163, __G_L_14124_stored_14228, __G_L_14124_stored_14237, __active_14153_alt_14208, _G_H_14127, _G_L_14124, _active_14153, _bucket_14138, _delta_14120, _hi_14141, _lo_14140, _start_14121, D, __active_14153_nnz_count_14211, ) = kernel_54f7079b0acd4d2aabe1a7f47d2782b6(__D_reached_14142_new_14163, __D_bucket_14122_prev_14152, D, _lo_14140, _hi_14141, ___D_reached_14142_new_14163_alt_14220, ___D_reached_14142_new_14163_in_dense_14222, __G_L_14124_stored_14228, __G_L_14124_stored_14237, __active_14153_alt_14208, _G_H_14127, _G_L_14124, _bucket_14138, _delta_14120, _start_14121, _active_14153, __active_14153_nnz_count_14211, __lo_14140_local_16711, __hi_14141_local_16714, ___active_14153_nnz_count_14211_local_16717, finch_size(__D_reached_14142_new_14163, 0))
                            ___active_14153_nnz_count_14211_local_16717 = glam_release!(___active_14153_nnz_count_14211_local_16717, glam_args)
                            __active_14153_use_dense_14212 = glam_release!(__active_14153_use_dense_14212, glam_args)
                            __hi_14141_local_16714 = glam_release!(__hi_14141_local_16714, glam_args)
                            __lo_14140_local_16711 = glam_release!(__lo_14140_local_16711, glam_args)
                            __active_14153_stored_14216 = glam_nnz(_active_14153, __active_14153_nnz_count_14211, 0)
                            __active_14153_size_14217 = glam_size(_active_14153, 0)
                            __active_14153_use_dense_14212 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            __active_14153_to_sparse_14218 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            (___D_reached_14142_new_14163_alt_14220, ___D_reached_14142_new_14163_in_dense_14222, __D_bucket_14122_prev_14152, __D_reached_14142_new_14163, __G_L_14124_stored_14228, __G_L_14124_stored_14237, __active_14153_alt_14208, __active_14153_to_sparse_14218, __active_14153_use_dense_14212, _G_H_14127, _G_L_14124, _active_14153, _bucket_14138, _delta_14120, _hi_14141, _lo_14140, _start_14121, D, ) = kernel_952d5f7153184475982b1e5a430c308c(__active_14153_stored_14216, __active_14153_size_14217, ___D_reached_14142_new_14163_alt_14220, ___D_reached_14142_new_14163_in_dense_14222, __D_bucket_14122_prev_14152, __D_reached_14142_new_14163, __G_L_14124_stored_14228, __G_L_14124_stored_14237, __active_14153_alt_14208, _G_H_14127, _G_L_14124, _active_14153, _bucket_14138, _delta_14120, _hi_14141, _lo_14140, _start_14121, D, __active_14153_use_dense_14212, __active_14153_to_sparse_14218)
                            __active_14153_size_14217 = glam_release!(__active_14153_size_14217, glam_args)
                            __active_14153_stored_14216 = glam_release!(__active_14153_stored_14216, glam_args)
                            if __active_14153_to_sparse_14218[]
                                __active_14153_to_sparse_14218 = glam_release!(__active_14153_to_sparse_14218, glam_args)
                                __active_14153_alt_14208 = glam_release!(__active_14153_alt_14208, glam_args)
                                __active_14153_alt_14208 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_14153, 0), ))
                                (___D_reached_14142_new_14163_alt_14220, ___D_reached_14142_new_14163_in_dense_14222, __D_bucket_14122_prev_14152, __D_reached_14142_new_14163, __G_L_14124_stored_14228, __G_L_14124_stored_14237, __active_14153_alt_14208, __active_14153_use_dense_14212, _G_H_14127, _G_L_14124, _active_14153, _bucket_14138, _delta_14120, _hi_14141, _lo_14140, _start_14121, D, ) = kernel_a78b6bb970f641f8ae5ed13fde511519(_active_14153, ___D_reached_14142_new_14163_alt_14220, ___D_reached_14142_new_14163_in_dense_14222, __D_bucket_14122_prev_14152, __D_reached_14142_new_14163, __G_L_14124_stored_14228, __G_L_14124_stored_14237, __active_14153_use_dense_14212, _G_H_14127, _G_L_14124, _bucket_14138, _delta_14120, _hi_14141, _lo_14140, _start_14121, D, __active_14153_alt_14208, finch_size(_active_14153, 0))
                            else
                                __active_14153_to_sparse_14218 = glam_release!(__active_14153_to_sparse_14218, glam_args)
                            end
                        else
                            __active_14153_alt_14208 = glam_release!(__active_14153_alt_14208, glam_args)
                            __active_14153_alt_14208 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_reached_14142_new_14163, 0), ))
                            __lo_14140_local_16765 = Finch.Scalar{0.0, Float64}(0.0)
                            __hi_14141_local_16768 = Finch.Scalar{0.0, Float64}(0.0)
                            (___D_reached_14142_new_14163_alt_14220, ___D_reached_14142_new_14163_in_dense_14222, __D_bucket_14122_prev_14152, __D_reached_14142_new_14163, __G_L_14124_stored_14228, __G_L_14124_stored_14237, __active_14153_alt_14208, __active_14153_use_dense_14212, _G_H_14127, _G_L_14124, _active_14153, _bucket_14138, _delta_14120, _hi_14141, _lo_14140, _start_14121, D, ) = kernel_15c2c7d66b3643689c6da97e52752857(__D_reached_14142_new_14163, __D_bucket_14122_prev_14152, D, _lo_14140, _hi_14141, ___D_reached_14142_new_14163_alt_14220, ___D_reached_14142_new_14163_in_dense_14222, __G_L_14124_stored_14228, __G_L_14124_stored_14237, __active_14153_use_dense_14212, _G_H_14127, _G_L_14124, _active_14153, _bucket_14138, _delta_14120, _start_14121, __active_14153_alt_14208, __lo_14140_local_16765, __hi_14141_local_16768, finch_size(__D_reached_14142_new_14163, 0))
                            __hi_14141_local_16768 = glam_release!(__hi_14141_local_16768, glam_args)
                            __lo_14140_local_16765 = glam_release!(__lo_14140_local_16765, glam_args)
                        end
                    else
                        (___D_reached_14142_new_14163_alt_14220, ___D_reached_14142_new_14163_in_dense_14222, __D_bucket_14122_prev_14152, __D_reached_14142_new_14163, __G_L_14124_stored_14228, __G_L_14124_stored_14237, __active_14153_alt_14208, _G_H_14127, _G_L_14124, _active_14153, _bucket_14138, _delta_14120, _hi_14141, _lo_14140, _start_14121, D, ) = kernel_c0cf71d0f69448cd9eb64bb4c0d6eca9(D, ___D_reached_14142_new_14163_alt_14220, ___D_reached_14142_new_14163_in_dense_14222, __D_bucket_14122_prev_14152, __D_reached_14142_new_14163, __G_L_14124_stored_14228, __G_L_14124_stored_14237, __active_14153_alt_14208, _G_H_14127, _G_L_14124, _active_14153, _bucket_14138, _delta_14120, _hi_14141, _lo_14140, _start_14121, finch_size(D, 0))
                        __active_14153_size_14213 = glam_size(_active_14153, 0)
                        ___D_reached_14142_new_14163_stored_14214 = glam_dimension_size(___D_reached_14142_new_14163_alt_14220, 0)
                        __active_14153_est_14215 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __active_14153_use_dense_14212 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (___D_reached_14142_new_14163_alt_14220, ___D_reached_14142_new_14163_in_dense_14222, __D_bucket_14122_prev_14152, __D_reached_14142_new_14163, __G_L_14124_stored_14228, __G_L_14124_stored_14237, __active_14153_alt_14208, __active_14153_use_dense_14212, _G_H_14127, _G_L_14124, _active_14153, _bucket_14138, _delta_14120, _hi_14141, _lo_14140, _start_14121, D, ) = kernel_36066eb0c3f542d6810fee00b222b9e7(___D_reached_14142_new_14163_stored_14214, __active_14153_size_14213, ___D_reached_14142_new_14163_alt_14220, ___D_reached_14142_new_14163_in_dense_14222, __D_bucket_14122_prev_14152, __D_reached_14142_new_14163, __G_L_14124_stored_14228, __G_L_14124_stored_14237, __active_14153_alt_14208, _G_H_14127, _G_L_14124, _active_14153, _bucket_14138, _delta_14120, _hi_14141, _lo_14140, _start_14121, D, __active_14153_est_14215, __active_14153_use_dense_14212)
                        ___D_reached_14142_new_14163_stored_14214 = glam_release!(___D_reached_14142_new_14163_stored_14214, glam_args)
                        __active_14153_est_14215 = glam_release!(__active_14153_est_14215, glam_args)
                        __active_14153_size_14213 = glam_release!(__active_14153_size_14213, glam_args)
                        if __active_14153_use_dense_14212[]
                            __active_14153_nnz_count_14211 = glam_release!(__active_14153_nnz_count_14211, glam_args)
                            _active_14153 = glam_release!(_active_14153, glam_args)
                            _active_14153 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(___D_reached_14142_new_14163_alt_14220, 0), ))
                            __active_14153_nnz_count_14211 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                            __lo_14140_local_16961 = Finch.Scalar{0.0, Float64}(0.0)
                            __hi_14141_local_16964 = Finch.Scalar{0.0, Float64}(0.0)
                            ___active_14153_nnz_count_14211_local_16967 = Finch.Scalar{0, Int64}(0)
                            (___D_reached_14142_new_14163_alt_14220, ___D_reached_14142_new_14163_in_dense_14222, __D_bucket_14122_prev_14152, __D_reached_14142_new_14163, __G_L_14124_stored_14228, __G_L_14124_stored_14237, __active_14153_alt_14208, _G_H_14127, _G_L_14124, _active_14153, _bucket_14138, _delta_14120, _hi_14141, _lo_14140, _start_14121, D, __active_14153_nnz_count_14211, ) = kernel_bdd2be44c0eb446b80fca537187001d6(___D_reached_14142_new_14163_alt_14220, __D_bucket_14122_prev_14152, D, _lo_14140, _hi_14141, ___D_reached_14142_new_14163_in_dense_14222, __D_reached_14142_new_14163, __G_L_14124_stored_14228, __G_L_14124_stored_14237, __active_14153_alt_14208, _G_H_14127, _G_L_14124, _bucket_14138, _delta_14120, _start_14121, _active_14153, __active_14153_nnz_count_14211, __lo_14140_local_16961, __hi_14141_local_16964, ___active_14153_nnz_count_14211_local_16967, finch_size(___D_reached_14142_new_14163_alt_14220, 0))
                            ___active_14153_nnz_count_14211_local_16967 = glam_release!(___active_14153_nnz_count_14211_local_16967, glam_args)
                            __active_14153_use_dense_14212 = glam_release!(__active_14153_use_dense_14212, glam_args)
                            __hi_14141_local_16964 = glam_release!(__hi_14141_local_16964, glam_args)
                            __lo_14140_local_16961 = glam_release!(__lo_14140_local_16961, glam_args)
                            __active_14153_stored_14216 = glam_nnz(_active_14153, __active_14153_nnz_count_14211, 0)
                            __active_14153_size_14217 = glam_size(_active_14153, 0)
                            __active_14153_use_dense_14212 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            __active_14153_to_sparse_14218 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            (___D_reached_14142_new_14163_alt_14220, ___D_reached_14142_new_14163_in_dense_14222, __D_bucket_14122_prev_14152, __D_reached_14142_new_14163, __G_L_14124_stored_14228, __G_L_14124_stored_14237, __active_14153_alt_14208, __active_14153_to_sparse_14218, __active_14153_use_dense_14212, _G_H_14127, _G_L_14124, _active_14153, _bucket_14138, _delta_14120, _hi_14141, _lo_14140, _start_14121, D, ) = kernel_952d5f7153184475982b1e5a430c308c(__active_14153_stored_14216, __active_14153_size_14217, ___D_reached_14142_new_14163_alt_14220, ___D_reached_14142_new_14163_in_dense_14222, __D_bucket_14122_prev_14152, __D_reached_14142_new_14163, __G_L_14124_stored_14228, __G_L_14124_stored_14237, __active_14153_alt_14208, _G_H_14127, _G_L_14124, _active_14153, _bucket_14138, _delta_14120, _hi_14141, _lo_14140, _start_14121, D, __active_14153_use_dense_14212, __active_14153_to_sparse_14218)
                            __active_14153_size_14217 = glam_release!(__active_14153_size_14217, glam_args)
                            __active_14153_stored_14216 = glam_release!(__active_14153_stored_14216, glam_args)
                            if __active_14153_to_sparse_14218[]
                                __active_14153_to_sparse_14218 = glam_release!(__active_14153_to_sparse_14218, glam_args)
                                __active_14153_alt_14208 = glam_release!(__active_14153_alt_14208, glam_args)
                                __active_14153_alt_14208 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_14153, 0), ))
                                (___D_reached_14142_new_14163_alt_14220, ___D_reached_14142_new_14163_in_dense_14222, __D_bucket_14122_prev_14152, __D_reached_14142_new_14163, __G_L_14124_stored_14228, __G_L_14124_stored_14237, __active_14153_alt_14208, __active_14153_use_dense_14212, _G_H_14127, _G_L_14124, _active_14153, _bucket_14138, _delta_14120, _hi_14141, _lo_14140, _start_14121, D, ) = kernel_a78b6bb970f641f8ae5ed13fde511519(_active_14153, ___D_reached_14142_new_14163_alt_14220, ___D_reached_14142_new_14163_in_dense_14222, __D_bucket_14122_prev_14152, __D_reached_14142_new_14163, __G_L_14124_stored_14228, __G_L_14124_stored_14237, __active_14153_use_dense_14212, _G_H_14127, _G_L_14124, _bucket_14138, _delta_14120, _hi_14141, _lo_14140, _start_14121, D, __active_14153_alt_14208, finch_size(_active_14153, 0))
                            else
                                __active_14153_to_sparse_14218 = glam_release!(__active_14153_to_sparse_14218, glam_args)
                            end
                        else
                            __active_14153_alt_14208 = glam_release!(__active_14153_alt_14208, glam_args)
                            __active_14153_alt_14208 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(___D_reached_14142_new_14163_alt_14220, 0), ))
                            __lo_14140_local_17015 = Finch.Scalar{0.0, Float64}(0.0)
                            __hi_14141_local_17018 = Finch.Scalar{0.0, Float64}(0.0)
                            (___D_reached_14142_new_14163_alt_14220, ___D_reached_14142_new_14163_in_dense_14222, __D_bucket_14122_prev_14152, __D_reached_14142_new_14163, __G_L_14124_stored_14228, __G_L_14124_stored_14237, __active_14153_alt_14208, __active_14153_use_dense_14212, _G_H_14127, _G_L_14124, _active_14153, _bucket_14138, _delta_14120, _hi_14141, _lo_14140, _start_14121, D, ) = kernel_25e30cdf66c444599891b4703df9b58e(___D_reached_14142_new_14163_alt_14220, __D_bucket_14122_prev_14152, D, _lo_14140, _hi_14141, ___D_reached_14142_new_14163_in_dense_14222, __D_reached_14142_new_14163, __G_L_14124_stored_14228, __G_L_14124_stored_14237, __active_14153_use_dense_14212, _G_H_14127, _G_L_14124, _active_14153, _bucket_14138, _delta_14120, _start_14121, __active_14153_alt_14208, __lo_14140_local_17015, __hi_14141_local_17018, finch_size(___D_reached_14142_new_14163_alt_14220, 0))
                            __hi_14141_local_17018 = glam_release!(__hi_14141_local_17018, glam_args)
                            __lo_14140_local_17015 = glam_release!(__lo_14140_local_17015, glam_args)
                        end
                    end
                    __active_14153_in_dense_14210 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (___D_reached_14142_new_14163_alt_14220, ___D_reached_14142_new_14163_in_dense_14222, __D_bucket_14122_prev_14152, __D_reached_14142_new_14163, __G_L_14124_stored_14228, __G_L_14124_stored_14237, __active_14153_alt_14208, __active_14153_in_dense_14210, __active_14153_use_dense_14212, _G_H_14127, _G_L_14124, _active_14153, _bucket_14138, _delta_14120, _hi_14141, _lo_14140, _start_14121, D, ) = kernel_b53bc0e68a3d46f1961f8334761989c3(__active_14153_use_dense_14212, ___D_reached_14142_new_14163_alt_14220, ___D_reached_14142_new_14163_in_dense_14222, __D_bucket_14122_prev_14152, __D_reached_14142_new_14163, __G_L_14124_stored_14228, __G_L_14124_stored_14237, __active_14153_alt_14208, _G_H_14127, _G_L_14124, _active_14153, _bucket_14138, _delta_14120, _hi_14141, _lo_14140, _start_14121, D, __active_14153_in_dense_14210)
                    if __active_14153_use_dense_14212[]
                        __active_14153_use_dense_14212 = glam_release!(__active_14153_use_dense_14212, glam_args)
                        _changed_14164 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __lo_14140_local_17164 = Finch.Scalar{0.0, Float64}(0.0)
                        __hi_14141_local_17167 = Finch.Scalar{0.0, Float64}(0.0)
                        __changed_14164_local_17170 = Finch.Scalar{false, Bool}(false)
                        (___D_reached_14142_new_14163_alt_14220, ___D_reached_14142_new_14163_in_dense_14222, __D_bucket_14122_prev_14152, __D_reached_14142_new_14163, __G_L_14124_stored_14228, __G_L_14124_stored_14237, __active_14153_alt_14208, __active_14153_in_dense_14210, _G_H_14127, _G_L_14124, _active_14153, _bucket_14138, _changed_14164, _delta_14120, _hi_14141, _lo_14140, _start_14121, D, ) = kernel_9888b48f88fc4af6a3555a9e1b3a4d61(_active_14153, D, _lo_14140, _hi_14141, __D_bucket_14122_prev_14152, ___D_reached_14142_new_14163_alt_14220, ___D_reached_14142_new_14163_in_dense_14222, __D_reached_14142_new_14163, __G_L_14124_stored_14228, __G_L_14124_stored_14237, __active_14153_alt_14208, __active_14153_in_dense_14210, _G_H_14127, _G_L_14124, _bucket_14138, _delta_14120, _start_14121, _changed_14164, __lo_14140_local_17164, __hi_14141_local_17167, __changed_14164_local_17170, finch_size(_active_14153, 0))
                        __changed_14164_local_17170 = glam_release!(__changed_14164_local_17170, glam_args)
                        __hi_14141_local_17167 = glam_release!(__hi_14141_local_17167, glam_args)
                        __lo_14140_local_17164 = glam_release!(__lo_14140_local_17164, glam_args)
                    else
                        __active_14153_use_dense_14212 = glam_release!(__active_14153_use_dense_14212, glam_args)
                        _changed_14164 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __lo_14140_local_17221 = Finch.Scalar{0.0, Float64}(0.0)
                        __hi_14141_local_17224 = Finch.Scalar{0.0, Float64}(0.0)
                        __changed_14164_local_17227 = Finch.Scalar{false, Bool}(false)
                        (___D_reached_14142_new_14163_alt_14220, ___D_reached_14142_new_14163_in_dense_14222, __D_bucket_14122_prev_14152, __D_reached_14142_new_14163, __G_L_14124_stored_14228, __G_L_14124_stored_14237, __active_14153_alt_14208, __active_14153_in_dense_14210, _G_H_14127, _G_L_14124, _active_14153, _bucket_14138, _changed_14164, _delta_14120, _hi_14141, _lo_14140, _start_14121, D, ) = kernel_2664ed2486c14702b1d7f79a5f723621(__active_14153_alt_14208, D, _lo_14140, _hi_14141, __D_bucket_14122_prev_14152, ___D_reached_14142_new_14163_alt_14220, ___D_reached_14142_new_14163_in_dense_14222, __D_reached_14142_new_14163, __G_L_14124_stored_14228, __G_L_14124_stored_14237, __active_14153_in_dense_14210, _G_H_14127, _G_L_14124, _active_14153, _bucket_14138, _delta_14120, _start_14121, _changed_14164, __lo_14140_local_17221, __hi_14141_local_17224, __changed_14164_local_17227, finch_size(__active_14153_alt_14208, 0))
                        __changed_14164_local_17227 = glam_release!(__changed_14164_local_17227, glam_args)
                        __hi_14141_local_17224 = glam_release!(__hi_14141_local_17224, glam_args)
                        __lo_14140_local_17221 = glam_release!(__lo_14140_local_17221, glam_args)
                    end
                end
                _changed_14164 = glam_release!(_changed_14164, glam_args)
                __active_14153_in_alt_14219 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (___D_reached_14142_new_14163_alt_14220, ___D_reached_14142_new_14163_in_dense_14222, __D_reached_14142_new_14163, __G_L_14124_stored_14228, __G_L_14124_stored_14237, __active_14153_alt_14208, __active_14153_in_alt_14219, _G_H_14127, _G_L_14124, _bucket_14138, _delta_14120, _hi_14141, _lo_14140, _start_14121, D, ) = kernel_aeaa2a9dfd6c43edacc07baebc95b070(__active_14153_in_dense_14210, ___D_reached_14142_new_14163_alt_14220, ___D_reached_14142_new_14163_in_dense_14222, __D_reached_14142_new_14163, __G_L_14124_stored_14228, __G_L_14124_stored_14237, __active_14153_alt_14208, _G_H_14127, _G_L_14124, _bucket_14138, _delta_14120, _hi_14141, _lo_14140, _start_14121, D, __active_14153_in_alt_14219)
                __D_bucket_14122_prev_14152 = glam_release!(__D_bucket_14122_prev_14152, glam_args)
                __active_14153_in_dense_14210 = glam_release!(__active_14153_in_dense_14210, glam_args)
                __active_14153_nnz_count_14211 = glam_release!(__active_14153_nnz_count_14211, glam_args)
                _active_14153 = glam_release!(_active_14153, glam_args)
                if __active_14153_in_alt_14219[]
                    __active_14153_in_alt_14219 = glam_release!(__active_14153_in_alt_14219, glam_args)
                else
                    __active_14153_in_alt_14219 = glam_release!(__active_14153_in_alt_14219, glam_args)
                end
                ___D_reached_14142_new_14163_in_alt_14242 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (___D_reached_14142_new_14163_alt_14220, ___D_reached_14142_new_14163_in_alt_14242, __D_reached_14142_new_14163, __G_L_14124_stored_14228, __G_L_14124_stored_14237, __active_14153_alt_14208, _G_H_14127, _G_L_14124, _bucket_14138, _delta_14120, _hi_14141, _lo_14140, _start_14121, D, ) = kernel_5bc92277dafa4b37ad1d52dab0dd4c90(___D_reached_14142_new_14163_in_dense_14222, ___D_reached_14142_new_14163_alt_14220, __D_reached_14142_new_14163, __G_L_14124_stored_14228, __G_L_14124_stored_14237, __active_14153_alt_14208, _G_H_14127, _G_L_14124, _bucket_14138, _delta_14120, _hi_14141, _lo_14140, _start_14121, D, ___D_reached_14142_new_14163_in_alt_14242)
                ___D_reached_14142_new_14163_in_dense_14222 = glam_release!(___D_reached_14142_new_14163_in_dense_14222, glam_args)
                if ___D_reached_14142_new_14163_in_alt_14242[]
                    ___D_reached_14142_new_14163_in_alt_14242 = glam_release!(___D_reached_14142_new_14163_in_alt_14242, glam_args)
                    ___D_reached_14142_new_14163_nnz_count_14223 = glam_release!(___D_reached_14142_new_14163_nnz_count_14223, glam_args)
                    __D_reached_14142_new_14163 = glam_release!(__D_reached_14142_new_14163, glam_args)
                    __D_reached_14142_new_14163 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(___D_reached_14142_new_14163_alt_14220, 0), ))
                    ___D_reached_14142_new_14163_nnz_count_14223 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    ____D_reached_14142_new_14163_nnz_count_14223_local_17305 = Finch.Scalar{0, Int64}(0)
                    (___D_reached_14142_new_14163_alt_14220, __D_reached_14142_new_14163, __G_L_14124_stored_14228, __G_L_14124_stored_14237, __active_14153_alt_14208, _G_H_14127, _G_L_14124, _bucket_14138, _delta_14120, _hi_14141, _lo_14140, _start_14121, D, ___D_reached_14142_new_14163_nnz_count_14223, ) = kernel_de455bf5664c4f2a87146df9f795c80f(___D_reached_14142_new_14163_alt_14220, __G_L_14124_stored_14228, __G_L_14124_stored_14237, __active_14153_alt_14208, _G_H_14127, _G_L_14124, _bucket_14138, _delta_14120, _hi_14141, _lo_14140, _start_14121, D, __D_reached_14142_new_14163, ___D_reached_14142_new_14163_nnz_count_14223, ____D_reached_14142_new_14163_nnz_count_14223_local_17305, finch_size(___D_reached_14142_new_14163_alt_14220, 0))
                    ____D_reached_14142_new_14163_nnz_count_14223_local_17305 = glam_release!(____D_reached_14142_new_14163_nnz_count_14223_local_17305, glam_args)
                else
                    ___D_reached_14142_new_14163_in_alt_14242 = glam_release!(___D_reached_14142_new_14163_in_alt_14242, glam_args)
                end
                _D_bucket_14122 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                _D_reached_heavy_14144 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), ))
                _remaining_14139 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                _condition_14146 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                __lo_14140_local_17357 = Finch.Scalar{0.0, Float64}(0.0)
                __hi_14141_local_17360 = Finch.Scalar{0.0, Float64}(0.0)
                __bucket_14138_local_17363 = Finch.Scalar{0, Int64}(0)
                __start_14121_local_17366 = Finch.Scalar{Inf, Float64}(Inf)
                __delta_14120_local_17369 = Finch.Scalar{0.0, Float64}(0.0)
                __remaining_14139_local_17372 = Finch.Scalar{0, Int64}(0)
                (___D_reached_14142_new_14163_alt_14220, __D_reached_14142_new_14163, __G_L_14124_stored_14228, __G_L_14124_stored_14237, __active_14153_alt_14208, _G_H_14127, _G_L_14124, _bucket_14138, _condition_14146, _delta_14120, _start_14121, D, ) = kernel_27543944a7154230bf21b4a9c41c55c7(D, _lo_14140, _hi_14141, _G_H_14127, _bucket_14138, _start_14121, _delta_14120, ___D_reached_14142_new_14163_alt_14220, __D_reached_14142_new_14163, __G_L_14124_stored_14228, __G_L_14124_stored_14237, __active_14153_alt_14208, _G_L_14124, _D_bucket_14122, _D_reached_heavy_14144, _remaining_14139, _condition_14146, __lo_14140_local_17357, __hi_14141_local_17360, __bucket_14138_local_17363, __start_14121_local_17366, __delta_14120_local_17369, __remaining_14139_local_17372, finch_size(D, 0))
                __bucket_14138_local_17363 = glam_release!(__bucket_14138_local_17363, glam_args)
                __delta_14120_local_17369 = glam_release!(__delta_14120_local_17369, glam_args)
                __hi_14141_local_17360 = glam_release!(__hi_14141_local_17360, glam_args)
                __lo_14140_local_17357 = glam_release!(__lo_14140_local_17357, glam_args)
                __remaining_14139_local_17372 = glam_release!(__remaining_14139_local_17372, glam_args)
                __start_14121_local_17366 = glam_release!(__start_14121_local_17366, glam_args)
                _D_bucket_14122 = glam_release!(_D_bucket_14122, glam_args)
                _D_reached_heavy_14144 = glam_release!(_D_reached_heavy_14144, glam_args)
                _hi_14141 = glam_release!(_hi_14141, glam_args)
                _lo_14140 = glam_release!(_lo_14140, glam_args)
                _remaining_14139 = glam_release!(_remaining_14139, glam_args)
            end
            _condition_14146 = glam_release!(_condition_14146, glam_args)
            ___D_reached_14142_new_14163_alt_14220 = glam_release!(___D_reached_14142_new_14163_alt_14220, glam_args)
            ___D_reached_14142_new_14163_nnz_count_14223 = glam_release!(___D_reached_14142_new_14163_nnz_count_14223, glam_args)
            __D_reached_14142_new_14163 = glam_release!(__D_reached_14142_new_14163, glam_args)
            __G_L_14124_stored_14228 = glam_release!(__G_L_14124_stored_14228, glam_args)
            __G_L_14124_stored_14237 = glam_release!(__G_L_14124_stored_14237, glam_args)
            __active_14153_alt_14208 = glam_release!(__active_14153_alt_14208, glam_args)
            _G_H_14127 = glam_release!(_G_H_14127, glam_args)
            _G_L_14124 = glam_release!(_G_L_14124, glam_args)
            _bucket_14138 = glam_release!(_bucket_14138, glam_args)
            _delta_14120 = glam_release!(_delta_14120, glam_args)
            _start_14121 = glam_release!(_start_14121, glam_args)
        end
    else
        _condition_14149 = glam_release!(_condition_14149, glam_args)
        _active_14157 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
        _D_prev_14156 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
        __active_14157_nnz_count_14246 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
        ___active_14157_nnz_count_14246_local_14335 = Finch.Scalar{0, Int64}(0)
        (_D_prev_14156, _active_14157, D, D_new, G, __active_14157_nnz_count_14246, ) = kernel_d3af784a5be146ee9a1b4a0858ba1875(D, D_new, G, _active_14157, _D_prev_14156, __active_14157_nnz_count_14246, ___active_14157_nnz_count_14246_local_14335, finch_size(D, 0))
        ___active_14157_nnz_count_14246_local_14335 = glam_release!(___active_14157_nnz_count_14246_local_14335, glam_args)
        _init_arg_14172 = glam_size(D_new, 0)
        D_new = glam_release!(D_new, glam_args)
        _D_new_new_14168 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_14172[]))), Int(_init_arg_14172[])))
        _init_arg_14172 = glam_release!(_init_arg_14172, glam_args)
        __D_new_new_14168_nnz_count_14259 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
        _changed_14169 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (_D_new_new_14168, _D_prev_14156, _active_14157, _changed_14169, D, G, ) = kernel_04d81638bdf544af9e4c010da5025dc1(_D_new_new_14168, _D_prev_14156, _active_14157, D, G, _changed_14169)
        _init_arg_14244 = glam_size(_active_14157, 0)
        __active_14157_alt_14243 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_14244[]))), Int(_init_arg_14244[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_14244[])), Finch.PlusOneVector(Int64[])))
        _init_arg_14244 = glam_release!(_init_arg_14244, glam_args)
        __active_14157_in_dense_14245 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (__active_14157_alt_14243, __active_14157_in_dense_14245, _D_new_new_14168, _D_prev_14156, _active_14157, _changed_14169, D, G, ) = kernel_d797cf6efab446cbbd322def5f5e400f(__active_14157_alt_14243, _D_new_new_14168, _D_prev_14156, _active_14157, _changed_14169, D, G, __active_14157_in_dense_14245)
        _init_arg_14257 = glam_size(_D_new_new_14168, 0)
        __D_new_new_14168_alt_14256 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_14257[]))), Int(_init_arg_14257[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_14257[])), Finch.PlusOneVector(Int64[])))
        _init_arg_14257 = glam_release!(_init_arg_14257, glam_args)
        __D_new_new_14168_in_dense_14258 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (__D_new_new_14168_alt_14256, __D_new_new_14168_in_dense_14258, __active_14157_alt_14243, __active_14157_in_dense_14245, _D_new_new_14168, _D_prev_14156, _active_14157, _changed_14169, D, G, ) = kernel_1b4047a731764c1dbab7d5facca52c57(__D_new_new_14168_alt_14256, __active_14157_alt_14243, __active_14157_in_dense_14245, _D_new_new_14168, _D_prev_14156, _active_14157, _changed_14169, D, G, __D_new_new_14168_in_dense_14258)
        _G_stored_14264 = glam_dimension_size(G, 1)
        _G_stored_14273 = glam_dimension_size(G, 1)
        while _changed_14169[]
            _changed_14169 = glam_release!(_changed_14169, glam_args)
            __D_new_new_14168_in_dense_14258 = glam_release!(__D_new_new_14168_in_dense_14258, glam_args)
            if __active_14157_in_dense_14245[]
                __active_14157_in_dense_14245 = glam_release!(__active_14157_in_dense_14245, glam_args)
                __D_new_new_14168_size_14261 = glam_size(_D_new_new_14168, 0)
                __active_14157_stored_14262 = glam_nnz(_active_14157, __active_14157_nnz_count_14246, 0)
                _G_size_14263 = glam_size(G, 0)
                __D_new_new_14168_est_14265 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __D_new_new_14168_use_dense_14260 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__D_new_new_14168_alt_14256, __D_new_new_14168_use_dense_14260, __active_14157_alt_14243, _D_new_new_14168, _D_prev_14156, _G_stored_14264, _G_stored_14273, _active_14157, D, G, ) = kernel_d31b6fa9d67e4030bac9740dc641c98c(__active_14157_stored_14262, _G_size_14263, _G_stored_14264, __D_new_new_14168_size_14261, __D_new_new_14168_alt_14256, __active_14157_alt_14243, _D_new_new_14168, _D_prev_14156, _G_stored_14273, _active_14157, D, G, __D_new_new_14168_est_14265, __D_new_new_14168_use_dense_14260)
                __D_new_new_14168_est_14265 = glam_release!(__D_new_new_14168_est_14265, glam_args)
                __D_new_new_14168_size_14261 = glam_release!(__D_new_new_14168_size_14261, glam_args)
                __active_14157_stored_14262 = glam_release!(__active_14157_stored_14262, glam_args)
                _G_size_14263 = glam_release!(_G_size_14263, glam_args)
                if __D_new_new_14168_use_dense_14260[]
                    __D_new_new_14168_nnz_count_14259 = glam_release!(__D_new_new_14168_nnz_count_14259, glam_args)
                    _D_new_new_14168 = glam_release!(_D_new_new_14168, glam_args)
                    _D_new_new_14168 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(G, 1), ))
                    __D_new_new_14168_nnz_count_14259 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    ___D_new_new_14168_nnz_count_14259_local_17520 = Finch.Scalar{0, Int64}(0)
                    (__D_new_new_14168_alt_14256, __active_14157_alt_14243, _D_new_new_14168, _D_prev_14156, _G_stored_14264, _G_stored_14273, _active_14157, D, G, __D_new_new_14168_nnz_count_14259, ) = kernel_6e3363be49f74b619cce7eea87b941fb(_active_14157, G, __D_new_new_14168_alt_14256, __active_14157_alt_14243, _D_prev_14156, _G_stored_14264, _G_stored_14273, D, _D_new_new_14168, __D_new_new_14168_nnz_count_14259, ___D_new_new_14168_nnz_count_14259_local_17520, finch_size(_active_14157, 0), finch_size(G, 1))
                    ___D_new_new_14168_nnz_count_14259_local_17520 = glam_release!(___D_new_new_14168_nnz_count_14259_local_17520, glam_args)
                    __D_new_new_14168_use_dense_14260 = glam_release!(__D_new_new_14168_use_dense_14260, glam_args)
                    __D_new_new_14168_stored_14266 = glam_nnz(_D_new_new_14168, __D_new_new_14168_nnz_count_14259, 0)
                    __D_new_new_14168_size_14267 = glam_size(_D_new_new_14168, 0)
                    __D_new_new_14168_use_dense_14260 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __D_new_new_14168_to_sparse_14268 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__D_new_new_14168_alt_14256, __D_new_new_14168_to_sparse_14268, __D_new_new_14168_use_dense_14260, __active_14157_alt_14243, _D_new_new_14168, _D_prev_14156, _G_stored_14264, _G_stored_14273, _active_14157, D, G, ) = kernel_60ef4c4b6e9f4eb3a2202f4250f40957(__D_new_new_14168_stored_14266, __D_new_new_14168_size_14267, __D_new_new_14168_alt_14256, __active_14157_alt_14243, _D_new_new_14168, _D_prev_14156, _G_stored_14264, _G_stored_14273, _active_14157, D, G, __D_new_new_14168_use_dense_14260, __D_new_new_14168_to_sparse_14268)
                    __D_new_new_14168_size_14267 = glam_release!(__D_new_new_14168_size_14267, glam_args)
                    __D_new_new_14168_stored_14266 = glam_release!(__D_new_new_14168_stored_14266, glam_args)
                    if __D_new_new_14168_to_sparse_14268[]
                        __D_new_new_14168_to_sparse_14268 = glam_release!(__D_new_new_14168_to_sparse_14268, glam_args)
                        __D_new_new_14168_alt_14256 = glam_release!(__D_new_new_14168_alt_14256, glam_args)
                        __D_new_new_14168_alt_14256 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_new_new_14168, 0), ))
                        (__D_new_new_14168_alt_14256, __D_new_new_14168_use_dense_14260, __active_14157_alt_14243, _D_new_new_14168, _D_prev_14156, _G_stored_14264, _G_stored_14273, _active_14157, D, G, ) = kernel_47fbca5259f94fa3b0dc23db69e663a8(_D_new_new_14168, __D_new_new_14168_use_dense_14260, __active_14157_alt_14243, _D_prev_14156, _G_stored_14264, _G_stored_14273, _active_14157, D, G, __D_new_new_14168_alt_14256, finch_size(_D_new_new_14168, 0))
                    else
                        __D_new_new_14168_to_sparse_14268 = glam_release!(__D_new_new_14168_to_sparse_14268, glam_args)
                    end
                else
                    __D_new_new_14168_alt_14256 = glam_release!(__D_new_new_14168_alt_14256, glam_args)
                    __D_new_new_14168_alt_14256 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(G, 1), ))
                    (__D_new_new_14168_alt_14256, __D_new_new_14168_use_dense_14260, __active_14157_alt_14243, _D_new_new_14168, _D_prev_14156, _G_stored_14264, _G_stored_14273, _active_14157, D, G, ) = kernel_78c96383eb434ecdac52d97cb8aacb21(_active_14157, G, __D_new_new_14168_use_dense_14260, __active_14157_alt_14243, _D_new_new_14168, _D_prev_14156, _G_stored_14264, _G_stored_14273, D, __D_new_new_14168_alt_14256, finch_size(_active_14157, 0), finch_size(G, 1))
                end
                __D_new_new_14168_in_dense_14258 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__D_new_new_14168_alt_14256, __D_new_new_14168_in_dense_14258, __active_14157_alt_14243, _D_new_new_14168, _D_prev_14156, _G_stored_14264, _G_stored_14273, _active_14157, D, G, ) = kernel_96da373828a4499db4361c4ec5da5186(__D_new_new_14168_use_dense_14260, __D_new_new_14168_alt_14256, __active_14157_alt_14243, _D_new_new_14168, _D_prev_14156, _G_stored_14264, _G_stored_14273, _active_14157, D, G, __D_new_new_14168_in_dense_14258)
                __D_new_new_14168_use_dense_14260 = glam_release!(__D_new_new_14168_use_dense_14260, glam_args)
            else
                __active_14157_in_dense_14245 = glam_release!(__active_14157_in_dense_14245, glam_args)
                __D_new_new_14168_size_14270 = glam_size(_D_new_new_14168, 0)
                ___active_14157_alt_14243_stored_14271 = glam_dimension_size(__active_14157_alt_14243, 0)
                _G_size_14272 = glam_size(G, 0)
                __D_new_new_14168_est_14274 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __D_new_new_14168_use_dense_14269 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__D_new_new_14168_alt_14256, __D_new_new_14168_use_dense_14269, __active_14157_alt_14243, _D_new_new_14168, _D_prev_14156, _G_stored_14264, _G_stored_14273, _active_14157, D, G, ) = kernel_783fbfb2b762471e98cb837d92466237(___active_14157_alt_14243_stored_14271, _G_size_14272, _G_stored_14273, __D_new_new_14168_size_14270, __D_new_new_14168_alt_14256, __active_14157_alt_14243, _D_new_new_14168, _D_prev_14156, _G_stored_14264, _active_14157, D, G, __D_new_new_14168_est_14274, __D_new_new_14168_use_dense_14269)
                ___active_14157_alt_14243_stored_14271 = glam_release!(___active_14157_alt_14243_stored_14271, glam_args)
                __D_new_new_14168_est_14274 = glam_release!(__D_new_new_14168_est_14274, glam_args)
                __D_new_new_14168_size_14270 = glam_release!(__D_new_new_14168_size_14270, glam_args)
                _G_size_14272 = glam_release!(_G_size_14272, glam_args)
                if __D_new_new_14168_use_dense_14269[]
                    __D_new_new_14168_nnz_count_14259 = glam_release!(__D_new_new_14168_nnz_count_14259, glam_args)
                    _D_new_new_14168 = glam_release!(_D_new_new_14168, glam_args)
                    _D_new_new_14168 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(G, 1), ))
                    __D_new_new_14168_nnz_count_14259 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    ___D_new_new_14168_nnz_count_14259_local_17713 = Finch.Scalar{0, Int64}(0)
                    (__D_new_new_14168_alt_14256, __active_14157_alt_14243, _D_new_new_14168, _D_prev_14156, _G_stored_14264, _G_stored_14273, _active_14157, D, G, __D_new_new_14168_nnz_count_14259, ) = kernel_5d1c655514884ee2a9defae3bf818883(__active_14157_alt_14243, G, __D_new_new_14168_alt_14256, _D_prev_14156, _G_stored_14264, _G_stored_14273, _active_14157, D, _D_new_new_14168, __D_new_new_14168_nnz_count_14259, ___D_new_new_14168_nnz_count_14259_local_17713, finch_size(__active_14157_alt_14243, 0), finch_size(G, 1))
                    ___D_new_new_14168_nnz_count_14259_local_17713 = glam_release!(___D_new_new_14168_nnz_count_14259_local_17713, glam_args)
                    __D_new_new_14168_use_dense_14269 = glam_release!(__D_new_new_14168_use_dense_14269, glam_args)
                    __D_new_new_14168_stored_14275 = glam_nnz(_D_new_new_14168, __D_new_new_14168_nnz_count_14259, 0)
                    __D_new_new_14168_size_14276 = glam_size(_D_new_new_14168, 0)
                    __D_new_new_14168_use_dense_14269 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __D_new_new_14168_to_sparse_14277 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__D_new_new_14168_alt_14256, __D_new_new_14168_to_sparse_14277, __D_new_new_14168_use_dense_14269, __active_14157_alt_14243, _D_new_new_14168, _D_prev_14156, _G_stored_14264, _G_stored_14273, _active_14157, D, G, ) = kernel_60ef4c4b6e9f4eb3a2202f4250f40957(__D_new_new_14168_stored_14275, __D_new_new_14168_size_14276, __D_new_new_14168_alt_14256, __active_14157_alt_14243, _D_new_new_14168, _D_prev_14156, _G_stored_14264, _G_stored_14273, _active_14157, D, G, __D_new_new_14168_use_dense_14269, __D_new_new_14168_to_sparse_14277)
                    __D_new_new_14168_size_14276 = glam_release!(__D_new_new_14168_size_14276, glam_args)
                    __D_new_new_14168_stored_14275 = glam_release!(__D_new_new_14168_stored_14275, glam_args)
                    if __D_new_new_14168_to_sparse_14277[]
                        __D_new_new_14168_to_sparse_14277 = glam_release!(__D_new_new_14168_to_sparse_14277, glam_args)
                        __D_new_new_14168_alt_14256 = glam_release!(__D_new_new_14168_alt_14256, glam_args)
                        __D_new_new_14168_alt_14256 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_new_new_14168, 0), ))
                        (__D_new_new_14168_alt_14256, __D_new_new_14168_use_dense_14269, __active_14157_alt_14243, _D_new_new_14168, _D_prev_14156, _G_stored_14264, _G_stored_14273, _active_14157, D, G, ) = kernel_47fbca5259f94fa3b0dc23db69e663a8(_D_new_new_14168, __D_new_new_14168_use_dense_14269, __active_14157_alt_14243, _D_prev_14156, _G_stored_14264, _G_stored_14273, _active_14157, D, G, __D_new_new_14168_alt_14256, finch_size(_D_new_new_14168, 0))
                    else
                        __D_new_new_14168_to_sparse_14277 = glam_release!(__D_new_new_14168_to_sparse_14277, glam_args)
                    end
                else
                    __D_new_new_14168_alt_14256 = glam_release!(__D_new_new_14168_alt_14256, glam_args)
                    __D_new_new_14168_alt_14256 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(G, 1), ))
                    (__D_new_new_14168_alt_14256, __D_new_new_14168_use_dense_14269, __active_14157_alt_14243, _D_new_new_14168, _D_prev_14156, _G_stored_14264, _G_stored_14273, _active_14157, D, G, ) = kernel_af6e2c5e255448f2bf5ba4499ef362f9(__active_14157_alt_14243, G, __D_new_new_14168_use_dense_14269, _D_new_new_14168, _D_prev_14156, _G_stored_14264, _G_stored_14273, _active_14157, D, __D_new_new_14168_alt_14256, finch_size(__active_14157_alt_14243, 0), finch_size(G, 1))
                end
                __D_new_new_14168_in_dense_14258 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__D_new_new_14168_alt_14256, __D_new_new_14168_in_dense_14258, __active_14157_alt_14243, _D_new_new_14168, _D_prev_14156, _G_stored_14264, _G_stored_14273, _active_14157, D, G, ) = kernel_96da373828a4499db4361c4ec5da5186(__D_new_new_14168_use_dense_14269, __D_new_new_14168_alt_14256, __active_14157_alt_14243, _D_new_new_14168, _D_prev_14156, _G_stored_14264, _G_stored_14273, _active_14157, D, G, __D_new_new_14168_in_dense_14258)
                __D_new_new_14168_use_dense_14269 = glam_release!(__D_new_new_14168_use_dense_14269, glam_args)
            end
            if __D_new_new_14168_in_dense_14258[]
                (__D_new_new_14168_alt_14256, __D_new_new_14168_in_dense_14258, __active_14157_alt_14243, _D_new_new_14168, _D_prev_14156, _G_stored_14264, _G_stored_14273, _active_14157, D, G, ) = kernel_3024795f8b2d40a2a1c7e3368ddf80b5(D, _D_new_new_14168, __D_new_new_14168_alt_14256, __D_new_new_14168_in_dense_14258, __active_14157_alt_14243, _D_prev_14156, _G_stored_14264, _G_stored_14273, _active_14157, G, finch_size(D, 0))
                __active_14157_size_14248 = glam_size(_active_14157, 0)
                _D_stored_14249 = glam_dimension_size(D, 0)
                __D_new_new_14168_stored_14250 = glam_nnz(_D_new_new_14168, __D_new_new_14168_nnz_count_14259, 0)
                __active_14157_est_14251 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __active_14157_use_dense_14247 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__D_new_new_14168_alt_14256, __D_new_new_14168_in_dense_14258, __active_14157_alt_14243, __active_14157_use_dense_14247, _D_new_new_14168, _D_prev_14156, _G_stored_14264, _G_stored_14273, _active_14157, D, G, ) = kernel_b4fe31c091004a52a21f71eb8e357697(_D_stored_14249, __D_new_new_14168_stored_14250, __active_14157_size_14248, __D_new_new_14168_alt_14256, __D_new_new_14168_in_dense_14258, __active_14157_alt_14243, _D_new_new_14168, _D_prev_14156, _G_stored_14264, _G_stored_14273, _active_14157, D, G, __active_14157_est_14251, __active_14157_use_dense_14247)
                __D_new_new_14168_stored_14250 = glam_release!(__D_new_new_14168_stored_14250, glam_args)
                __active_14157_est_14251 = glam_release!(__active_14157_est_14251, glam_args)
                __active_14157_size_14248 = glam_release!(__active_14157_size_14248, glam_args)
                _D_stored_14249 = glam_release!(_D_stored_14249, glam_args)
                if __active_14157_use_dense_14247[]
                    __active_14157_nnz_count_14246 = glam_release!(__active_14157_nnz_count_14246, glam_args)
                    _active_14157 = glam_release!(_active_14157, glam_args)
                    _active_14157 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_new_new_14168, 0), ))
                    __active_14157_nnz_count_14246 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    ___active_14157_nnz_count_14246_local_17998 = Finch.Scalar{0, Int64}(0)
                    (__D_new_new_14168_alt_14256, __D_new_new_14168_in_dense_14258, __active_14157_alt_14243, _D_new_new_14168, _D_prev_14156, _G_stored_14264, _G_stored_14273, _active_14157, D, G, __active_14157_nnz_count_14246, ) = kernel_d7de9ba5d5264122b948bdcb1de47331(_D_new_new_14168, _D_prev_14156, D, __D_new_new_14168_alt_14256, __D_new_new_14168_in_dense_14258, __active_14157_alt_14243, _G_stored_14264, _G_stored_14273, G, _active_14157, __active_14157_nnz_count_14246, ___active_14157_nnz_count_14246_local_17998, finch_size(_D_new_new_14168, 0))
                    ___active_14157_nnz_count_14246_local_17998 = glam_release!(___active_14157_nnz_count_14246_local_17998, glam_args)
                    __active_14157_use_dense_14247 = glam_release!(__active_14157_use_dense_14247, glam_args)
                    __active_14157_stored_14252 = glam_nnz(_active_14157, __active_14157_nnz_count_14246, 0)
                    __active_14157_size_14253 = glam_size(_active_14157, 0)
                    __active_14157_use_dense_14247 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __active_14157_to_sparse_14254 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__D_new_new_14168_alt_14256, __D_new_new_14168_in_dense_14258, __active_14157_alt_14243, __active_14157_to_sparse_14254, __active_14157_use_dense_14247, _D_new_new_14168, _D_prev_14156, _G_stored_14264, _G_stored_14273, _active_14157, D, G, ) = kernel_265d300d09364b5db07310cd37976b05(__active_14157_stored_14252, __active_14157_size_14253, __D_new_new_14168_alt_14256, __D_new_new_14168_in_dense_14258, __active_14157_alt_14243, _D_new_new_14168, _D_prev_14156, _G_stored_14264, _G_stored_14273, _active_14157, D, G, __active_14157_use_dense_14247, __active_14157_to_sparse_14254)
                    __active_14157_size_14253 = glam_release!(__active_14157_size_14253, glam_args)
                    __active_14157_stored_14252 = glam_release!(__active_14157_stored_14252, glam_args)
                    if __active_14157_to_sparse_14254[]
                        __active_14157_to_sparse_14254 = glam_release!(__active_14157_to_sparse_14254, glam_args)
                        __active_14157_alt_14243 = glam_release!(__active_14157_alt_14243, glam_args)
                        __active_14157_alt_14243 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_14157, 0), ))
                        (__D_new_new_14168_alt_14256, __D_new_new_14168_in_dense_14258, __active_14157_alt_14243, __active_14157_use_dense_14247, _D_new_new_14168, _D_prev_14156, _G_stored_14264, _G_stored_14273, _active_14157, D, G, ) = kernel_91b7808709564fd8af8715c36a8bda30(_active_14157, __D_new_new_14168_alt_14256, __D_new_new_14168_in_dense_14258, __active_14157_use_dense_14247, _D_new_new_14168, _D_prev_14156, _G_stored_14264, _G_stored_14273, D, G, __active_14157_alt_14243, finch_size(_active_14157, 0))
                    else
                        __active_14157_to_sparse_14254 = glam_release!(__active_14157_to_sparse_14254, glam_args)
                    end
                else
                    __active_14157_alt_14243 = glam_release!(__active_14157_alt_14243, glam_args)
                    __active_14157_alt_14243 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_new_new_14168, 0), ))
                    (__D_new_new_14168_alt_14256, __D_new_new_14168_in_dense_14258, __active_14157_alt_14243, __active_14157_use_dense_14247, _D_new_new_14168, _D_prev_14156, _G_stored_14264, _G_stored_14273, _active_14157, D, G, ) = kernel_221be81bd1f84980988a546ef7d98002(_D_new_new_14168, _D_prev_14156, D, __D_new_new_14168_alt_14256, __D_new_new_14168_in_dense_14258, __active_14157_use_dense_14247, _G_stored_14264, _G_stored_14273, _active_14157, G, __active_14157_alt_14243, finch_size(_D_new_new_14168, 0))
                end
            else
                (__D_new_new_14168_alt_14256, __D_new_new_14168_in_dense_14258, __active_14157_alt_14243, _D_new_new_14168, _D_prev_14156, _G_stored_14264, _G_stored_14273, _active_14157, D, G, ) = kernel_35cb1cfaec854da48c9f2286ba196d61(D, __D_new_new_14168_alt_14256, __D_new_new_14168_in_dense_14258, __active_14157_alt_14243, _D_new_new_14168, _D_prev_14156, _G_stored_14264, _G_stored_14273, _active_14157, G, finch_size(D, 0))
                __active_14157_size_14248 = glam_size(_active_14157, 0)
                _D_stored_14249 = glam_dimension_size(D, 0)
                __D_new_new_14168_stored_14250 = glam_dimension_size(__D_new_new_14168_alt_14256, 0)
                __active_14157_est_14251 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __active_14157_use_dense_14247 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__D_new_new_14168_alt_14256, __D_new_new_14168_in_dense_14258, __active_14157_alt_14243, __active_14157_use_dense_14247, _D_new_new_14168, _D_prev_14156, _G_stored_14264, _G_stored_14273, _active_14157, D, G, ) = kernel_b4fe31c091004a52a21f71eb8e357697(_D_stored_14249, __D_new_new_14168_stored_14250, __active_14157_size_14248, __D_new_new_14168_alt_14256, __D_new_new_14168_in_dense_14258, __active_14157_alt_14243, _D_new_new_14168, _D_prev_14156, _G_stored_14264, _G_stored_14273, _active_14157, D, G, __active_14157_est_14251, __active_14157_use_dense_14247)
                __D_new_new_14168_stored_14250 = glam_release!(__D_new_new_14168_stored_14250, glam_args)
                __active_14157_est_14251 = glam_release!(__active_14157_est_14251, glam_args)
                __active_14157_size_14248 = glam_release!(__active_14157_size_14248, glam_args)
                _D_stored_14249 = glam_release!(_D_stored_14249, glam_args)
                if __active_14157_use_dense_14247[]
                    __active_14157_nnz_count_14246 = glam_release!(__active_14157_nnz_count_14246, glam_args)
                    _active_14157 = glam_release!(_active_14157, glam_args)
                    _active_14157 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__D_new_new_14168_alt_14256, 0), ))
                    __active_14157_nnz_count_14246 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    ___active_14157_nnz_count_14246_local_18168 = Finch.Scalar{0, Int64}(0)
                    (__D_new_new_14168_alt_14256, __D_new_new_14168_in_dense_14258, __active_14157_alt_14243, _D_new_new_14168, _D_prev_14156, _G_stored_14264, _G_stored_14273, _active_14157, D, G, __active_14157_nnz_count_14246, ) = kernel_d6fe5c7c25454fb7bbd0d84bcf9e19c6(__D_new_new_14168_alt_14256, _D_prev_14156, D, __D_new_new_14168_in_dense_14258, __active_14157_alt_14243, _D_new_new_14168, _G_stored_14264, _G_stored_14273, G, _active_14157, __active_14157_nnz_count_14246, ___active_14157_nnz_count_14246_local_18168, finch_size(__D_new_new_14168_alt_14256, 0))
                    ___active_14157_nnz_count_14246_local_18168 = glam_release!(___active_14157_nnz_count_14246_local_18168, glam_args)
                    __active_14157_use_dense_14247 = glam_release!(__active_14157_use_dense_14247, glam_args)
                    __active_14157_stored_14252 = glam_nnz(_active_14157, __active_14157_nnz_count_14246, 0)
                    __active_14157_size_14253 = glam_size(_active_14157, 0)
                    __active_14157_use_dense_14247 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __active_14157_to_sparse_14254 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__D_new_new_14168_alt_14256, __D_new_new_14168_in_dense_14258, __active_14157_alt_14243, __active_14157_to_sparse_14254, __active_14157_use_dense_14247, _D_new_new_14168, _D_prev_14156, _G_stored_14264, _G_stored_14273, _active_14157, D, G, ) = kernel_265d300d09364b5db07310cd37976b05(__active_14157_stored_14252, __active_14157_size_14253, __D_new_new_14168_alt_14256, __D_new_new_14168_in_dense_14258, __active_14157_alt_14243, _D_new_new_14168, _D_prev_14156, _G_stored_14264, _G_stored_14273, _active_14157, D, G, __active_14157_use_dense_14247, __active_14157_to_sparse_14254)
                    __active_14157_size_14253 = glam_release!(__active_14157_size_14253, glam_args)
                    __active_14157_stored_14252 = glam_release!(__active_14157_stored_14252, glam_args)
                    if __active_14157_to_sparse_14254[]
                        __active_14157_to_sparse_14254 = glam_release!(__active_14157_to_sparse_14254, glam_args)
                        __active_14157_alt_14243 = glam_release!(__active_14157_alt_14243, glam_args)
                        __active_14157_alt_14243 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_14157, 0), ))
                        (__D_new_new_14168_alt_14256, __D_new_new_14168_in_dense_14258, __active_14157_alt_14243, __active_14157_use_dense_14247, _D_new_new_14168, _D_prev_14156, _G_stored_14264, _G_stored_14273, _active_14157, D, G, ) = kernel_91b7808709564fd8af8715c36a8bda30(_active_14157, __D_new_new_14168_alt_14256, __D_new_new_14168_in_dense_14258, __active_14157_use_dense_14247, _D_new_new_14168, _D_prev_14156, _G_stored_14264, _G_stored_14273, D, G, __active_14157_alt_14243, finch_size(_active_14157, 0))
                    else
                        __active_14157_to_sparse_14254 = glam_release!(__active_14157_to_sparse_14254, glam_args)
                    end
                else
                    __active_14157_alt_14243 = glam_release!(__active_14157_alt_14243, glam_args)
                    __active_14157_alt_14243 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_new_new_14168_alt_14256, 0), ))
                    (__D_new_new_14168_alt_14256, __D_new_new_14168_in_dense_14258, __active_14157_alt_14243, __active_14157_use_dense_14247, _D_new_new_14168, _D_prev_14156, _G_stored_14264, _G_stored_14273, _active_14157, D, G, ) = kernel_e51faee7fde94dac9f7dbfc6ca1f2ecf(__D_new_new_14168_alt_14256, _D_prev_14156, D, __D_new_new_14168_in_dense_14258, __active_14157_use_dense_14247, _D_new_new_14168, _G_stored_14264, _G_stored_14273, _active_14157, G, __active_14157_alt_14243, finch_size(__D_new_new_14168_alt_14256, 0))
                end
            end
            __active_14157_in_dense_14245 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__D_new_new_14168_alt_14256, __D_new_new_14168_in_dense_14258, __active_14157_alt_14243, __active_14157_in_dense_14245, __active_14157_use_dense_14247, _D_new_new_14168, _D_prev_14156, _G_stored_14264, _G_stored_14273, _active_14157, D, G, ) = kernel_edaa2fd1a70b42008358ada244067e3d(__active_14157_use_dense_14247, __D_new_new_14168_alt_14256, __D_new_new_14168_in_dense_14258, __active_14157_alt_14243, _D_new_new_14168, _D_prev_14156, _G_stored_14264, _G_stored_14273, _active_14157, D, G, __active_14157_in_dense_14245)
            if __active_14157_use_dense_14247[]
                __active_14157_use_dense_14247 = glam_release!(__active_14157_use_dense_14247, glam_args)
                _changed_14169 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                __changed_14169_local_18303 = Finch.Scalar{false, Bool}(false)
                (__D_new_new_14168_alt_14256, __D_new_new_14168_in_dense_14258, __active_14157_alt_14243, __active_14157_in_dense_14245, _D_new_new_14168, _D_prev_14156, _G_stored_14264, _G_stored_14273, _active_14157, _changed_14169, D, G, ) = kernel_7ed7c9d798d8499189b0804c29548779(_active_14157, D, _D_prev_14156, __D_new_new_14168_alt_14256, __D_new_new_14168_in_dense_14258, __active_14157_alt_14243, __active_14157_in_dense_14245, _D_new_new_14168, _G_stored_14264, _G_stored_14273, G, _changed_14169, __changed_14169_local_18303, finch_size(_active_14157, 0))
                __changed_14169_local_18303 = glam_release!(__changed_14169_local_18303, glam_args)
            else
                __active_14157_use_dense_14247 = glam_release!(__active_14157_use_dense_14247, glam_args)
                _changed_14169 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                __changed_14169_local_18340 = Finch.Scalar{false, Bool}(false)
                (__D_new_new_14168_alt_14256, __D_new_new_14168_in_dense_14258, __active_14157_alt_14243, __active_14157_in_dense_14245, _D_new_new_14168, _D_prev_14156, _G_stored_14264, _G_stored_14273, _active_14157, _changed_14169, D, G, ) = kernel_62131f7fe2d643218089066bbe6359aa(__active_14157_alt_14243, D, _D_prev_14156, __D_new_new_14168_alt_14256, __D_new_new_14168_in_dense_14258, __active_14157_in_dense_14245, _D_new_new_14168, _G_stored_14264, _G_stored_14273, _active_14157, G, _changed_14169, __changed_14169_local_18340, finch_size(__active_14157_alt_14243, 0))
                __changed_14169_local_18340 = glam_release!(__changed_14169_local_18340, glam_args)
            end
        end
        _changed_14169 = glam_release!(_changed_14169, glam_args)
        __active_14157_in_alt_14255 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (__D_new_new_14168_in_dense_14258, __active_14157_in_alt_14255, D, ) = kernel_b288d895e0054e67afef326d3ea84a45(__active_14157_in_dense_14245, __D_new_new_14168_in_dense_14258, D, __active_14157_in_alt_14255)
        __D_new_new_14168_alt_14256 = glam_release!(__D_new_new_14168_alt_14256, glam_args)
        __D_new_new_14168_nnz_count_14259 = glam_release!(__D_new_new_14168_nnz_count_14259, glam_args)
        __active_14157_alt_14243 = glam_release!(__active_14157_alt_14243, glam_args)
        __active_14157_in_dense_14245 = glam_release!(__active_14157_in_dense_14245, glam_args)
        __active_14157_nnz_count_14246 = glam_release!(__active_14157_nnz_count_14246, glam_args)
        _D_new_new_14168 = glam_release!(_D_new_new_14168, glam_args)
        _D_prev_14156 = glam_release!(_D_prev_14156, glam_args)
        _G_stored_14264 = glam_release!(_G_stored_14264, glam_args)
        _G_stored_14273 = glam_release!(_G_stored_14273, glam_args)
        _active_14157 = glam_release!(_active_14157, glam_args)
        if __active_14157_in_alt_14255[]
            __active_14157_in_alt_14255 = glam_release!(__active_14157_in_alt_14255, glam_args)
        else
            __active_14157_in_alt_14255 = glam_release!(__active_14157_in_alt_14255, glam_args)
        end
        __D_new_new_14168_in_alt_14278 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (__D_new_new_14168_in_alt_14278, D, ) = kernel_4cb988eb0b90475cb11e864d6b615c55(__D_new_new_14168_in_dense_14258, D, __D_new_new_14168_in_alt_14278)
        __D_new_new_14168_in_dense_14258 = glam_release!(__D_new_new_14168_in_dense_14258, glam_args)
        if __D_new_new_14168_in_alt_14278[]
            __D_new_new_14168_in_alt_14278 = glam_release!(__D_new_new_14168_in_alt_14278, glam_args)
        else
            __D_new_new_14168_in_alt_14278 = glam_release!(__D_new_new_14168_in_alt_14278, glam_args)
        end
    end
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
