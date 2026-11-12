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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #ok#14107 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#14108 :: FiberTensorFType(ElementLevelFType(fv=False)), ##ok#14107_local#14141 :: LocalScalarFType(_fill_value=StaticFill(np.True_), _element_type=finch.bool)
# produces: #condition#14108, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(true, Bool[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Scalar{true, Bool}(true)
        v6 = 1
        v7 = 1
        v8 = 1
        v9 = 1
    Finch.@finch_kernel function kernel_4de89b980d274a38be6a34528a47ec2f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v2 .= Inf
        for v12 = 1:v6
            for v13 = 1:v7
                v2[v13,v12] <<Finch.initwrite(Inf)>>= ifelse(v0[v13,v12],0.0,Inf)
            end
        end
        v5 .= true
        for v14 = 1:v8
            for v15 = 1:v9
                v5[] &= (0 <= v1[v15,v14])
            end
        end
        v4 .= false
        v4[] <<Finch.initwrite(false)>>= v5[]
        return v4,v2,v1
    end
end)

# block kernel 1
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#14075 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14076 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##start#14076_local#14158 :: LocalScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: #delta#14075, #start#14076, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v4 = Finch.Scalar{Inf, Float64}(Inf)
        v5 = 1
        v6 = 1
    Finch.@finch_kernel function kernel_69aa36f6796e4438a0dd45e69a791650(v0,v1,v2,v3,v4,v5,v6)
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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#14075 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#14077 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #start#14076 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #ok#14086 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#14106 :: FiberTensorFType(ElementLevelFType(fv=False)), ##delta#14075_local#14193 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##ok#14086_local#14196 :: LocalScalarFType(_fill_value=StaticFill(np.True_), _element_type=finch.bool)
# produces: #D_bucket#14077, #condition#14106, #delta#14075, #start#14076, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(true, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{true, Bool}(true)
        v9 = 1
        v10 = 1
    Finch.@finch_kernel function kernel_64eafe81d200403da00c8ebc0e90c000(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v7 .= 0.0
        v7[] := v1[]
        v8 .= true
        for v15 = 1:v9
            for v16 = 1:v10
                let v17 = v0[v16,v15]
                    v8[] &= Finch.or(isequal(v17,Inf),!((v7[] <= v17)))
                end
            end
        end
        v6 .= false
        v6[] <<Finch.initwrite(false)>>= v8[]
        return v2,v6,v1,v3,v4,v0
    end
end)

# block kernel 3
# arguments: #delta#14075 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14076 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#14087 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#14088 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#14094 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #bucket#14087, #condition#14094, #delta#14075, #start#14076, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_c8d08442a65a4408aa39ea5e6ace5a75(v0,v1,v2,v3,v4,v5,v6)
        v4[] := 0
        v5[] := 1
        v6 .= false
        v6[] <<Finch.initwrite(false)>>= (v5[] > 0)
        return v4,v6,v0,v1,v2,v3
    end
end)

# block kernel 4
# arguments: #start#14076 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#14087 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14075 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#14089 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14090 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #changed#14109 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #bucket#14087, #changed#14109, #delta#14075, #hi#14090, #lo#14089, #start#14076, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_2d037d50a23b46efae18c37179baeadb(v0,v1,v2,v3,v4,v5,v6,v7)
        v5[] := (v0[] + (v1[] * v2[]))
        v6[] := (v0[] + ((v1[] + 1) * v2[]))
        v7[] := true
        return v1,v7,v2,v6,v5,v0,v3,v4
    end
end)

# block kernel 5
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#14089 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14090 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#14087 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14075 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14076 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_prev#14110 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#14077 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#14091 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #changed#14109 :: FiberTensorFType(ElementLevelFType(fv=False)), ##lo#14089_local#14317 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#14090_local#14320 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##changed#14109_local#14323 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: #bucket#14087, #changed#14109, #delta#14075, #hi#14090, #lo#14089, #start#14076, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{false, Bool}(false)
        v14 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_1f4be214660a47229fa6ce69a6457303(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v11 .= 0.0
        v11[] := v1[]
        v12 .= 0.0
        v12[] := v2[]
        v7 .= Inf
        v8 .= Inf
        for v24 = 1:v14
            for v25 = 1:v15
                let v26 = v0[v25,v24]
                    v7[v25,v24] <<Finch.initwrite(Inf)>>= v26
                    v8[v25,v24] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v26 >= v11[]),(v26 < v12[])),v26,Inf)
                end
            end
        end
        v9 .= Inf
        for v27 = 1:v14
            for v28 = 1:v15
                let v29 = v8[v28,v27]
                    if !isequal(v29,Inf)
                        for v30 = 1:v15
                            let v31 = v3[v30,v28]
                                if !isequal((v29 + v31),Inf)
                                    v9[v30,v27] <<min>>= (v29 + v31)
                                end
                            end
                        end
                    end
                end
            end
        end
        for v32 = 1:v14
            for v33 = 1:v15
                v0[v33,v32] <<min>>= v9[v33,v32]
            end
        end
        v13 .= false
        for v34 = 1:v14
            for v35 = 1:v15
                v13[] |= !isequal(v0[v35,v34],v7[v35,v34])
            end
        end
        v10 .= false
        v10[] := v13[]
        return v4,v10,v5,v2,v1,v6,v0,v3
    end
end)

# block kernel 6
# arguments: #bucket#14087 :: FiberTensorFType(ElementLevelFType(fv=0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #start#14076 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#14075 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #remaining#14088 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#14094 :: FiberTensorFType(ElementLevelFType(fv=False)), ##bucket#14087_local#14346 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64), ##start#14076_local#14349 :: LocalScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64), ##delta#14075_local#14352 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##remaining#14088_local#14355 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: #bucket#14087, #condition#14094, #delta#14075, #start#14076, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = Finch.Scalar{Inf, Float64}(Inf)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_222a335c601140fdbf0f8151f6dbe346(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v7 .= 0
        v7[] := v0[]
        v8 .= Inf
        v8[] := v2[]
        v9 .= 0.0
        v9[] := v3[]
        v7[] += 1
        v10 .= 0
        for v15 = 1:v11
            for v16 = 1:v12
                let v17 = v1[v16,v15]
                    v10[] += Finch.and((v17 >= (v8[] + (v7[] * v9[]))),!isequal(v17,Inf))
                end
            end
        end
        v6 .= false
        v6[] <<Finch.initwrite(false)>>= (v10[] > 0)
        v0 .= 0
        v0[] := v7[]
        return v0,v6,v3,v2,v1,v4
    end
end)

# block kernel 7
# arguments: #delta#14075 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#14077 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #start#14076 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#14080 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#14083 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#14095 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#14096 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#14105 :: FiberTensorFType(ElementLevelFType(fv=False)), ##delta#14075_local#14251 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: #D_bucket#14077, #G_H#14083, #G_L#14080, #bucket#14095, #condition#14105, #delta#14075, #start#14076, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_cd946ac29b0c41429ce4c9dee485469f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v10 .= 0.0
        v10[] := v0[]
        v5 .= Inf
        v6 .= Inf
        for v21 = 1:v11
            for v22 = 1:v12
                let v23 = v1[v22,v21]
                    if !isequal(ifelse(!((v10[] <= v23)),v23,Inf),Inf)
                        v5[v22,v21] <<Finch.initwrite(Inf)>>= ifelse(!((v10[] <= v23)),v23,Inf)
                    end
                    if !isequal(ifelse((v10[] <= v23),v23,Inf),Inf)
                        v6[v22,v21] <<Finch.initwrite(Inf)>>= ifelse((v10[] <= v23),v23,Inf)
                    end
                end
            end
        end
        v7[] := 0
        v8[] := 1
        v9 .= false
        v9[] <<Finch.initwrite(false)>>= (v8[] > 0)
        return v2,v6,v5,v7,v9,v0,v3,v4
    end
end)

# block kernel 8
# arguments: #start#14076 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#14095 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14075 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#14077 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#14083 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#14080 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#14097 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14098 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #changed#14113 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#14077, #G_H#14083, #G_L#14080, #bucket#14095, #changed#14113, #delta#14075, #hi#14098, #lo#14097, #start#14076, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_919dab0e2a7c4eff92bb993168936593(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v7[] := (v0[] + (v1[] * v2[]))
        v8[] := (v0[] + ((v1[] + 1) * v2[]))
        v9[] := true
        return v3,v4,v5,v1,v9,v2,v8,v7,v0,v6
    end
end)

# block kernel 9
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#14097 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14098 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#14080 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#14083 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#14095 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14075 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14076 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_prev#14114 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#14077 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#14099 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #changed#14113 :: FiberTensorFType(ElementLevelFType(fv=False)), ##lo#14097_local#14433 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#14098_local#14436 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##changed#14113_local#14439 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: #D_bucket#14077, #G_H#14083, #G_L#14080, #bucket#14095, #changed#14113, #delta#14075, #hi#14098, #lo#14097, #start#14076, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{false, Bool}(false)
        v15 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_323b9d2ab62c43b2a11f932fe0eeec10(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v12 .= 0.0
        v12[] := v1[]
        v13 .= 0.0
        v13[] := v2[]
        v8 .= Inf
        v9 .= Inf
        for v27 = 1:v15
            for v28 = 1:v16
                let v29 = v0[v28,v27]
                    v8[v28,v27] <<Finch.initwrite(Inf)>>= v29
                    v9[v28,v27] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v29 >= v12[]),(v29 < v13[])),v29,Inf)
                end
            end
        end
        v10 .= Inf
        for v30 = 1:v15
            for v31 = 1:v16
                let v32 = v9[v31,v30]
                    if !isequal(v32,Inf)
                        for v33 = 1:v16
                            let v34 = v3[v33,v31]
                                if !isequal((v32 + v34),Inf)
                                    v10[v33,v30] <<min>>= (v32 + v34)
                                end
                            end
                        end
                    end
                end
            end
        end
        for v35 = 1:v15
            for v36 = 1:v16
                v0[v36,v35] <<min>>= v10[v36,v35]
            end
        end
        v14 .= false
        for v37 = 1:v15
            for v38 = 1:v16
                v14[] |= !isequal(v0[v38,v37],v8[v38,v37])
            end
        end
        v11 .= false
        v11[] := v14[]
        return v9,v4,v3,v5,v11,v6,v2,v1,v7,v0
    end
end)

# block kernel 10
# arguments: #D_bucket#14077 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#14083 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#14095 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#14076 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#14075 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#14080 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#14102 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #remaining#14096 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#14105 :: FiberTensorFType(ElementLevelFType(fv=False)), ##bucket#14095_local#14479 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64), ##start#14076_local#14482 :: LocalScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64), ##delta#14075_local#14485 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##remaining#14096_local#14488 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: #D_bucket#14077, #G_H#14083, #G_L#14080, #bucket#14095, #condition#14105, #delta#14075, #start#14076, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Scalar{Inf, Float64}(Inf)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = 1
        v15 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_d1b057a56d2c4b2c8a1bdd37cc0a0db3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17)
        v10 .= 0
        v10[] := v3[]
        v11 .= Inf
        v11[] := v4[]
        v12 .= 0.0
        v12[] := v5[]
        v7 .= Inf
        for v24 = 1:v14
            for v25 = 1:v15
                let v26 = v0[v25,v24]
                    if !isequal(v26,Inf)
                        for v27 = 1:v17
                            let v28 = v1[v27,v25]
                                if !isequal((v26 + v28),Inf)
                                    v7[v27,v24] <<min>>= (v26 + v28)
                                end
                            end
                        end
                    end
                end
            end
        end
        for v29 = 1:v14
            for v30 = 1:v17
                v2[v30,v29] <<min>>= v7[v30,v29]
            end
        end
        v10[] += 1
        v13 .= 0
        for v31 = 1:v14
            for v32 = 1:v17
                let v33 = v2[v32,v31]
                    v13[] += Finch.and((v33 >= (v11[] + (v10[] * v12[]))),!isequal(v33,Inf))
                end
            end
        end
        v9 .= false
        v9[] <<Finch.initwrite(false)>>= (v13[] > 0)
        v3 .= 0
        v3[] := v10[]
        return v0,v1,v6,v3,v9,v5,v4,v2
    end
end)

# block kernel 11
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#14117 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #changed#14117, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_4ee6fad9c6e3464d9f6b0198bd89bc0f(v0,v1,v2)
        v2[] := true
        return v2,v0,v1
    end
end)

# block kernel 12
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#14118 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #changed#14117 :: FiberTensorFType(ElementLevelFType(fv=False)), ##changed#14117_local#14518 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: #changed#14117, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = 1
        v7 = 1
    Finch.@finch_kernel function kernel_ca645faae0514e24b89332df284b898e(v0,v1,v2,v3,v4,v5,v6,v7)
        v2 .= Inf
        v3 .= Inf
        for v14 = 1:v6
            for v15 = 1:v7
                let v16 = v0[v15,v14]
                    v2[v15,v14] <<Finch.initwrite(Inf)>>= v16
                    if !isequal(v16,Inf)
                        for v17 = 1:v7
                            v3[v17,v14] <<min>>= (v16 + v1[v17,v15])
                        end
                    end
                end
            end
        end
        for v18 = 1:v6
            for v19 = 1:v7
                v0[v19,v18] <<min>>= v3[v19,v18]
            end
        end
        v5 .= false
        for v20 = 1:v6
            for v21 = 1:v7
                v5[] |= !isequal(v0[v21,v20],v2[v21,v20])
            end
        end
        v4 .= false
        v4[] := v5[]
        return v4,v0,v1
    end
end)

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
    local D, _ok_14107, _condition_14108, __ok_14107_local_14141, _delta_14075, _start_14076, __start_14076_local_14158, _init_arg_14078, _init_arg_14079, _D_bucket_14077, _ok_14086, _condition_14106, __delta_14075_local_14193, __ok_14086_local_14196, _bucket_14087, _remaining_14088, _condition_14094, _lo_14089, _hi_14090, _changed_14109, _D_prev_14110, _D_reached_14091, __lo_14089_local_14317, __hi_14090_local_14320, __changed_14109_local_14323, __bucket_14087_local_14346, __start_14076_local_14349, __delta_14075_local_14352, __remaining_14088_local_14355, _G_L_14080, _G_H_14083, _bucket_14095, _remaining_14096, _condition_14105, __delta_14075_local_14251, _lo_14097, _hi_14098, _changed_14113, _D_prev_14114, _D_reached_14099, __lo_14097_local_14433, __hi_14098_local_14436, __changed_14113_local_14439, _D_reached_heavy_14102, __bucket_14095_local_14479, __start_14076_local_14482, __delta_14075_local_14485, __remaining_14096_local_14488, _changed_14117, _D_prev_14118, D_new, __changed_14117_local_14518
    glam_args = (G, S, )
    D = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(S, 0), finch_size(S, 1), ))
    _ok_14107 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _condition_14108 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    __ok_14107_local_14141 = Finch.Scalar{true, Bool}(true)
    (_condition_14108, D, G, ) = kernel_4de89b980d274a38be6a34528a47ec2f(S, G, D, _ok_14107, _condition_14108, __ok_14107_local_14141, finch_size(S, 0), finch_size(S, 1), finch_size(G, 0), finch_size(G, 1))
    __ok_14107_local_14141 = glam_release!(__ok_14107_local_14141, glam_args)
    _ok_14107 = glam_release!(_ok_14107, glam_args)
    if _condition_14108[]
        _condition_14108 = glam_release!(_condition_14108, glam_args)
        _delta_14075 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _start_14076 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
        __start_14076_local_14158 = Finch.Scalar{Inf, Float64}(Inf)
        (_delta_14075, _start_14076, D, G, ) = kernel_69aa36f6796e4438a0dd45e69a791650(D, G, _delta_14075, _start_14076, __start_14076_local_14158, finch_size(D, 0), finch_size(D, 1))
        __start_14076_local_14158 = glam_release!(__start_14076_local_14158, glam_args)
        _init_arg_14078 = glam_size(D, 0)
        _init_arg_14079 = glam_size(D, 1)
        _D_bucket_14077 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_14078[]) * Int(_init_arg_14079[]))), Int(_init_arg_14079[])), Int(_init_arg_14078[])))
        _init_arg_14078 = glam_release!(_init_arg_14078, glam_args)
        _init_arg_14079 = glam_release!(_init_arg_14079, glam_args)
        _ok_14086 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _condition_14106 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        __delta_14075_local_14193 = Finch.Scalar{0.0, Float64}(0.0)
        __ok_14086_local_14196 = Finch.Scalar{true, Bool}(true)
        (_D_bucket_14077, _condition_14106, _delta_14075, _start_14076, D, G, ) = kernel_64eafe81d200403da00c8ebc0e90c000(G, _delta_14075, _D_bucket_14077, _start_14076, D, _ok_14086, _condition_14106, __delta_14075_local_14193, __ok_14086_local_14196, finch_size(G, 0), finch_size(G, 1))
        __delta_14075_local_14193 = glam_release!(__delta_14075_local_14193, glam_args)
        __ok_14086_local_14196 = glam_release!(__ok_14086_local_14196, glam_args)
        _ok_14086 = glam_release!(_ok_14086, glam_args)
        if _condition_14106[]
            _condition_14106 = glam_release!(_condition_14106, glam_args)
            _bucket_14087 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _remaining_14088 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _condition_14094 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_bucket_14087, _condition_14094, _delta_14075, _start_14076, D, G, ) = kernel_c8d08442a65a4408aa39ea5e6ace5a75(_delta_14075, _start_14076, D, G, _bucket_14087, _remaining_14088, _condition_14094)
            _D_bucket_14077 = glam_release!(_D_bucket_14077, glam_args)
            _remaining_14088 = glam_release!(_remaining_14088, glam_args)
            while _condition_14094[]
                _condition_14094 = glam_release!(_condition_14094, glam_args)
                _lo_14089 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_14090 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _changed_14109 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_bucket_14087, _changed_14109, _delta_14075, _hi_14090, _lo_14089, _start_14076, D, G, ) = kernel_2d037d50a23b46efae18c37179baeadb(_start_14076, _bucket_14087, _delta_14075, D, G, _lo_14089, _hi_14090, _changed_14109)
                while _changed_14109[]
                    _changed_14109 = glam_release!(_changed_14109, glam_args)
                    _D_prev_14110 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                    _D_bucket_14077 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                    _D_reached_14091 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), finch_size(D, 1), ))
                    _changed_14109 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __lo_14089_local_14317 = Finch.Scalar{0.0, Float64}(0.0)
                    __hi_14090_local_14320 = Finch.Scalar{0.0, Float64}(0.0)
                    __changed_14109_local_14323 = Finch.Scalar{false, Bool}(false)
                    (_bucket_14087, _changed_14109, _delta_14075, _hi_14090, _lo_14089, _start_14076, D, G, ) = kernel_1f4be214660a47229fa6ce69a6457303(D, _lo_14089, _hi_14090, G, _bucket_14087, _delta_14075, _start_14076, _D_prev_14110, _D_bucket_14077, _D_reached_14091, _changed_14109, __lo_14089_local_14317, __hi_14090_local_14320, __changed_14109_local_14323, finch_size(D, 0), finch_size(D, 1))
                    __changed_14109_local_14323 = glam_release!(__changed_14109_local_14323, glam_args)
                    __hi_14090_local_14320 = glam_release!(__hi_14090_local_14320, glam_args)
                    __lo_14089_local_14317 = glam_release!(__lo_14089_local_14317, glam_args)
                    _D_bucket_14077 = glam_release!(_D_bucket_14077, glam_args)
                    _D_prev_14110 = glam_release!(_D_prev_14110, glam_args)
                    _D_reached_14091 = glam_release!(_D_reached_14091, glam_args)
                end
                _changed_14109 = glam_release!(_changed_14109, glam_args)
                _remaining_14088 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _condition_14094 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __bucket_14087_local_14346 = Finch.Scalar{0, Int64}(0)
                __start_14076_local_14349 = Finch.Scalar{Inf, Float64}(Inf)
                __delta_14075_local_14352 = Finch.Scalar{0.0, Float64}(0.0)
                __remaining_14088_local_14355 = Finch.Scalar{0, Int64}(0)
                (_bucket_14087, _condition_14094, _delta_14075, _start_14076, D, G, ) = kernel_222a335c601140fdbf0f8151f6dbe346(_bucket_14087, D, _start_14076, _delta_14075, G, _remaining_14088, _condition_14094, __bucket_14087_local_14346, __start_14076_local_14349, __delta_14075_local_14352, __remaining_14088_local_14355, finch_size(D, 0), finch_size(D, 1))
                __bucket_14087_local_14346 = glam_release!(__bucket_14087_local_14346, glam_args)
                __delta_14075_local_14352 = glam_release!(__delta_14075_local_14352, glam_args)
                __remaining_14088_local_14355 = glam_release!(__remaining_14088_local_14355, glam_args)
                __start_14076_local_14349 = glam_release!(__start_14076_local_14349, glam_args)
                _hi_14090 = glam_release!(_hi_14090, glam_args)
                _lo_14089 = glam_release!(_lo_14089, glam_args)
                _remaining_14088 = glam_release!(_remaining_14088, glam_args)
            end
            _condition_14094 = glam_release!(_condition_14094, glam_args)
            _bucket_14087 = glam_release!(_bucket_14087, glam_args)
            _delta_14075 = glam_release!(_delta_14075, glam_args)
            _start_14076 = glam_release!(_start_14076, glam_args)
        else
            _condition_14106 = glam_release!(_condition_14106, glam_args)
            _G_L_14080 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            _G_H_14083 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            _bucket_14095 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _remaining_14096 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _condition_14105 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            __delta_14075_local_14251 = Finch.Scalar{0.0, Float64}(0.0)
            (_D_bucket_14077, _G_H_14083, _G_L_14080, _bucket_14095, _condition_14105, _delta_14075, _start_14076, D, ) = kernel_cd946ac29b0c41429ce4c9dee485469f(_delta_14075, G, _D_bucket_14077, _start_14076, D, _G_L_14080, _G_H_14083, _bucket_14095, _remaining_14096, _condition_14105, __delta_14075_local_14251, finch_size(G, 0), finch_size(G, 1))
            __delta_14075_local_14251 = glam_release!(__delta_14075_local_14251, glam_args)
            _remaining_14096 = glam_release!(_remaining_14096, glam_args)
            while _condition_14105[]
                _condition_14105 = glam_release!(_condition_14105, glam_args)
                _lo_14097 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_14098 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _changed_14113 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_D_bucket_14077, _G_H_14083, _G_L_14080, _bucket_14095, _changed_14113, _delta_14075, _hi_14098, _lo_14097, _start_14076, D, ) = kernel_919dab0e2a7c4eff92bb993168936593(_start_14076, _bucket_14095, _delta_14075, _D_bucket_14077, _G_H_14083, _G_L_14080, D, _lo_14097, _hi_14098, _changed_14113)
                while _changed_14113[]
                    _changed_14113 = glam_release!(_changed_14113, glam_args)
                    _D_bucket_14077 = glam_release!(_D_bucket_14077, glam_args)
                    _D_prev_14114 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                    _D_bucket_14077 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                    _D_reached_14099 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), finch_size(D, 1), ))
                    _changed_14113 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __lo_14097_local_14433 = Finch.Scalar{0.0, Float64}(0.0)
                    __hi_14098_local_14436 = Finch.Scalar{0.0, Float64}(0.0)
                    __changed_14113_local_14439 = Finch.Scalar{false, Bool}(false)
                    (_D_bucket_14077, _G_H_14083, _G_L_14080, _bucket_14095, _changed_14113, _delta_14075, _hi_14098, _lo_14097, _start_14076, D, ) = kernel_323b9d2ab62c43b2a11f932fe0eeec10(D, _lo_14097, _hi_14098, _G_L_14080, _G_H_14083, _bucket_14095, _delta_14075, _start_14076, _D_prev_14114, _D_bucket_14077, _D_reached_14099, _changed_14113, __lo_14097_local_14433, __hi_14098_local_14436, __changed_14113_local_14439, finch_size(D, 0), finch_size(D, 1))
                    __changed_14113_local_14439 = glam_release!(__changed_14113_local_14439, glam_args)
                    __hi_14098_local_14436 = glam_release!(__hi_14098_local_14436, glam_args)
                    __lo_14097_local_14433 = glam_release!(__lo_14097_local_14433, glam_args)
                    _D_prev_14114 = glam_release!(_D_prev_14114, glam_args)
                    _D_reached_14099 = glam_release!(_D_reached_14099, glam_args)
                end
                _changed_14113 = glam_release!(_changed_14113, glam_args)
                _D_reached_heavy_14102 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_14077, 0), finch_size(_G_H_14083, 1), ))
                _remaining_14096 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _condition_14105 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __bucket_14095_local_14479 = Finch.Scalar{0, Int64}(0)
                __start_14076_local_14482 = Finch.Scalar{Inf, Float64}(Inf)
                __delta_14075_local_14485 = Finch.Scalar{0.0, Float64}(0.0)
                __remaining_14096_local_14488 = Finch.Scalar{0, Int64}(0)
                (_D_bucket_14077, _G_H_14083, _G_L_14080, _bucket_14095, _condition_14105, _delta_14075, _start_14076, D, ) = kernel_d1b057a56d2c4b2c8a1bdd37cc0a0db3(_D_bucket_14077, _G_H_14083, D, _bucket_14095, _start_14076, _delta_14075, _G_L_14080, _D_reached_heavy_14102, _remaining_14096, _condition_14105, __bucket_14095_local_14479, __start_14076_local_14482, __delta_14075_local_14485, __remaining_14096_local_14488, finch_size(_D_bucket_14077, 0), finch_size(_D_bucket_14077, 1), finch_size(_G_H_14083, 1))
                __bucket_14095_local_14479 = glam_release!(__bucket_14095_local_14479, glam_args)
                __delta_14075_local_14485 = glam_release!(__delta_14075_local_14485, glam_args)
                __remaining_14096_local_14488 = glam_release!(__remaining_14096_local_14488, glam_args)
                __start_14076_local_14482 = glam_release!(__start_14076_local_14482, glam_args)
                _D_reached_heavy_14102 = glam_release!(_D_reached_heavy_14102, glam_args)
                _hi_14098 = glam_release!(_hi_14098, glam_args)
                _lo_14097 = glam_release!(_lo_14097, glam_args)
                _remaining_14096 = glam_release!(_remaining_14096, glam_args)
            end
            _condition_14105 = glam_release!(_condition_14105, glam_args)
            _D_bucket_14077 = glam_release!(_D_bucket_14077, glam_args)
            _G_H_14083 = glam_release!(_G_H_14083, glam_args)
            _G_L_14080 = glam_release!(_G_L_14080, glam_args)
            _bucket_14095 = glam_release!(_bucket_14095, glam_args)
            _delta_14075 = glam_release!(_delta_14075, glam_args)
            _start_14076 = glam_release!(_start_14076, glam_args)
        end
    else
        _condition_14108 = glam_release!(_condition_14108, glam_args)
        _changed_14117 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_changed_14117, D, G, ) = kernel_4ee6fad9c6e3464d9f6b0198bd89bc0f(D, G, _changed_14117)
        while _changed_14117[]
            _changed_14117 = glam_release!(_changed_14117, glam_args)
            _D_prev_14118 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
            D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
            _changed_14117 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            __changed_14117_local_14518 = Finch.Scalar{false, Bool}(false)
            (_changed_14117, D, G, ) = kernel_ca645faae0514e24b89332df284b898e(D, G, _D_prev_14118, D_new, _changed_14117, __changed_14117_local_14518, finch_size(D, 0), finch_size(D, 1))
            __changed_14117_local_14518 = glam_release!(__changed_14117_local_14518, glam_args)
            _D_prev_14118 = glam_release!(_D_prev_14118, glam_args)
            D_new = glam_release!(D_new, glam_args)
        end
        _changed_14117 = glam_release!(_changed_14117, glam_args)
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
