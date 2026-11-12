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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #ok#14566 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#14567 :: FiberTensorFType(ElementLevelFType(fv=False)), ##ok#14566_local#14628 :: LocalScalarFType(_fill_value=StaticFill(np.True_), _element_type=finch.bool)
# produces: #condition#14567, D, G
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
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#14534 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14535 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##start#14535_local#14645 :: LocalScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: #delta#14534, #start#14535, D, G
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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#14534 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#14536 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #start#14535 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #ok#14545 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#14565 :: FiberTensorFType(ElementLevelFType(fv=False)), ##delta#14534_local#14680 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##ok#14545_local#14683 :: LocalScalarFType(_fill_value=StaticFill(np.True_), _element_type=finch.bool)
# produces: #D_bucket#14536, #condition#14565, #delta#14534, #start#14535, D, G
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
# arguments: #delta#14534 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14535 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#14546 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#14547 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#14553 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #bucket#14546, #condition#14553, #delta#14534, #start#14535, D, G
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
# arguments: #start#14535 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#14546 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14534 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#14548 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14549 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #changed#14568 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #bucket#14546, #changed#14568, #delta#14534, #hi#14549, #lo#14548, #start#14535, D, G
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
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#14548 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14549 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#14546 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14534 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14535 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_prev#14569 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#14536 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#14550 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #changed#14568 :: FiberTensorFType(ElementLevelFType(fv=False)), ##lo#14548_local#14804 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#14549_local#14807 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##changed#14568_local#14810 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##D_bucket#14536_prev#14580, #bucket#14546, #changed#14568, #delta#14534, #hi#14549, #lo#14548, #start#14535, D, G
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
    Finch.@finch_kernel function kernel_207491018b134ee4bd23779a19e3939c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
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
                v13[] |= ifelse(!isequal(v9[v35,v34],Inf),!isequal(v0[v35,v34],v7[v35,v34]),false)
            end
        end
        v10 .= false
        v10[] := v13[]
        return v8,v4,v10,v5,v2,v1,v6,v0,v3
    end
end)

# block kernel 6
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#14548 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14549 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#14536_prev#14580 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#14546 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14534 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14535 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_prev#14569 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#14536 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#14581 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #D_reached#14550 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #changed#14568 :: FiberTensorFType(ElementLevelFType(fv=False)), ##lo#14548_local#14900 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#14549_local#14903 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##changed#14568_local#14906 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##D_bucket#14536_prev#14580, #bucket#14546, #changed#14568, #delta#14534, #hi#14549, #lo#14548, #start#14535, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{false, Bool}(false)
        v16 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_cf90411454984b21804deb101ed704f5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v13 .= 0.0
        v13[] := v1[]
        v14 .= 0.0
        v14[] := v2[]
        v8 .= Inf
        v9 .= Inf
        for v30 = 1:v16
            for v31 = 1:v17
                let v32 = v0[v31,v30]
                    v8[v31,v30] <<Finch.initwrite(Inf)>>= v32
                    v9[v31,v30] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v32 >= v13[]),(v32 < v14[])),v32,Inf)
                end
            end
        end
        v10 .= false
        for v33 = 1:v16
            for v34 = 1:v17
                let v35 = v9[v34,v33]
                    let v36 = v3[v34,v33]
                        if !isequal(!isequal(v36,v35),false)
                            v10[v34,v33] <<Finch.initwrite(false)>>= !isequal(v36,v35)
                        end
                    end
                end
            end
        end
        v11 .= Inf
        for v37 = 1:v16
            for v38 = 1:v17
                let v39 = v9[v38,v37]
                    let v40 = v10[v38,v37]
                        if v40
                            v3[v38,v37] := v39
                        end
                        if !isequal(v40,false)
                            if !isequal(v39,Inf)
                                for v41 = 1:v17
                                    let v42 = v4[v41,v38]
                                        if !isequal((ifelse(v40,0,Inf) + v39 + v42),Inf)
                                            v11[v41,v37] <<min>>= (ifelse(v40,0,Inf) + v39 + v42)
                                        end
                                    end
                                end
                            end
                        end
                    end
                end
            end
        end
        for v43 = 1:v16
            for v44 = 1:v17
                v0[v44,v43] <<min>>= v11[v44,v43]
            end
        end
        v15 .= false
        for v45 = 1:v16
            for v46 = 1:v17
                v15[] |= ifelse(!isequal(v11[v46,v45],Inf),!isequal(v0[v46,v45],v8[v46,v45]),false)
            end
        end
        v12 .= false
        v12[] := v15[]
        return v3,v5,v12,v6,v2,v1,v7,v0,v4
    end
end)

# block kernel 7
# arguments: #bucket#14546 :: FiberTensorFType(ElementLevelFType(fv=0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #start#14535 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#14534 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #remaining#14547 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#14553 :: FiberTensorFType(ElementLevelFType(fv=False)), ##bucket#14546_local#14833 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64), ##start#14535_local#14836 :: LocalScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64), ##delta#14534_local#14839 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##remaining#14547_local#14842 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: #bucket#14546, #condition#14553, #delta#14534, #start#14535, D, G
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

# block kernel 8
# arguments: #delta#14534 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#14536 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #start#14535 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#14539 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#14542 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#14554 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#14555 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#14564 :: FiberTensorFType(ElementLevelFType(fv=False)), ##delta#14534_local#14738 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: #D_bucket#14536, #G_H#14542, #G_L#14539, #bucket#14554, #condition#14564, #delta#14534, #start#14535, D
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

# block kernel 9
# arguments: #start#14535 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#14554 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14534 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#14536 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#14542 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#14539 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#14556 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #changed#14572 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#14536, #G_H#14542, #G_L#14539, #bucket#14554, #changed#14572, #delta#14534, #hi#14557, #lo#14556, #start#14535, D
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

# block kernel 10
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#14556 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#14539 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#14542 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#14554 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14534 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14535 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_prev#14573 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#14536 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#14536_prev#14582 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#14558 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #changed#14572 :: FiberTensorFType(ElementLevelFType(fv=False)), ##lo#14556_local#14990 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#14557_local#14993 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##changed#14572_local#14996 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##D_bucket#14536_prev#14582, #D_bucket#14536, #G_H#14542, #G_L#14539, #bucket#14554, #changed#14572, #delta#14534, #hi#14557, #lo#14556, #start#14535, D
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
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{false, Bool}(false)
        v16 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_889a7ddd356a4e718b7b59dec852dee7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v13 .= 0.0
        v13[] := v1[]
        v14 .= 0.0
        v14[] := v2[]
        v8 .= Inf
        v9 .= Inf
        for v30 = 1:v16
            for v31 = 1:v17
                let v32 = v0[v31,v30]
                    v8[v31,v30] <<Finch.initwrite(Inf)>>= v32
                    v9[v31,v30] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v32 >= v13[]),(v32 < v14[])),v32,Inf)
                end
            end
        end
        v10 .= Inf
        v11 .= Inf
        for v33 = 1:v16
            for v34 = 1:v17
                let v35 = v9[v34,v33]
                    v10[v34,v33] <<Finch.initwrite(Inf)>>= v35
                    if !isequal(v35,Inf)
                        for v36 = 1:v17
                            let v37 = v3[v36,v34]
                                if !isequal((v35 + v37),Inf)
                                    v11[v36,v33] <<min>>= (v35 + v37)
                                end
                            end
                        end
                    end
                end
            end
        end
        for v38 = 1:v16
            for v39 = 1:v17
                v0[v39,v38] <<min>>= v11[v39,v38]
            end
        end
        v15 .= false
        for v40 = 1:v16
            for v41 = 1:v17
                v15[] |= ifelse(!isequal(v11[v41,v40],Inf),!isequal(v0[v41,v40],v8[v41,v40]),false)
            end
        end
        v12 .= false
        v12[] := v15[]
        return v10,v9,v4,v3,v5,v12,v6,v2,v1,v7,v0
    end
end)

# block kernel 11
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#14556 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#14536_prev#14582 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#14539 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#14542 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#14554 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14534 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14535 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_prev#14573 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#14536 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#14583 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #D_reached#14558 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #changed#14572 :: FiberTensorFType(ElementLevelFType(fv=False)), ##lo#14556_local#15113 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#14557_local#15116 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##changed#14572_local#15119 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##D_bucket#14536_prev#14582, #D_bucket#14536, #G_H#14542, #G_L#14539, #bucket#14554, #changed#14572, #delta#14534, #hi#14557, #lo#14556, #start#14535, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Scalar{false, Bool}(false)
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_9048abdfba514fd3a468630fe0d0219b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v14 .= 0.0
        v14[] := v1[]
        v15 .= 0.0
        v15[] := v2[]
        v9 .= Inf
        v10 .= Inf
        for v33 = 1:v17
            for v34 = 1:v18
                let v35 = v0[v34,v33]
                    v9[v34,v33] <<Finch.initwrite(Inf)>>= v35
                    v10[v34,v33] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v35 >= v14[]),(v35 < v15[])),v35,Inf)
                end
            end
        end
        v11 .= false
        for v36 = 1:v17
            for v37 = 1:v18
                let v38 = v10[v37,v36]
                    let v39 = v3[v37,v36]
                        if !isequal(!isequal(v39,v38),false)
                            v11[v37,v36] <<Finch.initwrite(false)>>= !isequal(v39,v38)
                        end
                    end
                end
            end
        end
        v12 .= Inf
        for v40 = 1:v17
            for v41 = 1:v18
                let v42 = v10[v41,v40]
                    let v43 = v11[v41,v40]
                        if v43
                            v3[v41,v40] := v42
                        end
                        if !isequal(v43,false)
                            if !isequal(v42,Inf)
                                for v44 = 1:v18
                                    let v45 = v4[v44,v41]
                                        if !isequal((ifelse(v43,0,Inf) + v42 + v45),Inf)
                                            v12[v44,v40] <<min>>= (ifelse(v43,0,Inf) + v42 + v45)
                                        end
                                    end
                                end
                            end
                        end
                    end
                end
            end
        end
        for v46 = 1:v17
            for v47 = 1:v18
                v0[v47,v46] <<min>>= v12[v47,v46]
            end
        end
        v16 .= false
        for v48 = 1:v17
            for v49 = 1:v18
                v16[] |= ifelse(!isequal(v12[v49,v48],Inf),!isequal(v0[v49,v48],v9[v49,v48]),false)
            end
        end
        v13 .= false
        v13[] := v16[]
        return v3,v10,v5,v4,v6,v13,v7,v2,v1,v8,v0
    end
end)

# block kernel 12
# arguments: #D_bucket#14536 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#14542 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#14554 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#14535 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#14534 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#14539 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#14536_prev#14584 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#14561 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #remaining#14555 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#14564 :: FiberTensorFType(ElementLevelFType(fv=False)), ##bucket#14554_local#15042 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64), ##start#14535_local#15045 :: LocalScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64), ##delta#14534_local#15048 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##remaining#14555_local#15051 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##D_bucket#14536_prev#14584, #D_bucket#14536, #G_H#14542, #G_L#14539, #bucket#14554, #condition#14564, #delta#14534, #start#14535, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Scalar{Inf, Float64}(Inf)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = 1
        v16 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_b43d8f313bf349d69e5d77acd30dc7aa(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18)
        v11 .= 0
        v11[] := v3[]
        v12 .= Inf
        v12[] := v4[]
        v13 .= 0.0
        v13[] := v5[]
        v7 .= Inf
        v8 .= Inf
        for v27 = 1:v15
            for v28 = 1:v16
                let v29 = v0[v28,v27]
                    v7[v28,v27] <<Finch.initwrite(Inf)>>= v29
                    if !isequal(v29,Inf)
                        for v30 = 1:v18
                            let v31 = v1[v30,v28]
                                if !isequal((v29 + v31),Inf)
                                    v8[v30,v27] <<min>>= (v29 + v31)
                                end
                            end
                        end
                    end
                end
            end
        end
        for v32 = 1:v15
            for v33 = 1:v18
                v2[v33,v32] <<min>>= v8[v33,v32]
            end
        end
        v11[] += 1
        v14 .= 0
        for v34 = 1:v15
            for v35 = 1:v18
                let v36 = v2[v35,v34]
                    v14[] += Finch.and((v36 >= (v12[] + (v11[] * v13[]))),!isequal(v36,Inf))
                end
            end
        end
        v10 .= false
        v10[] <<Finch.initwrite(false)>>= (v14[] > 0)
        v3 .= 0
        v3[] := v11[]
        return v7,v0,v1,v6,v3,v10,v5,v4,v2
    end
end)

# block kernel 13
# arguments: #start#14535 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#14554 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14534 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#14536_prev#14584 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#14536 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#14542 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#14539 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#14556 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #changed#14572 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#14536_prev#14584, #D_bucket#14536, #G_H#14542, #G_L#14539, #bucket#14554, #changed#14572, #delta#14534, #hi#14557, #lo#14556, #start#14535, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_5c6859a0b4204baab0478afafadd1aaf(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v8[] := (v0[] + (v1[] * v2[]))
        v9[] := (v0[] + ((v1[] + 1) * v2[]))
        v10[] := true
        return v3,v4,v5,v6,v1,v10,v2,v9,v8,v0,v7
    end
end)

# block kernel 14
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#14556 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#14539 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#14536_prev#14584 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#14542 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#14554 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14534 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14535 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_prev#14573 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#14536 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#14536_prev#14582 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#14558 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #changed#14572 :: FiberTensorFType(ElementLevelFType(fv=False)), ##lo#14556_local#15211 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#14557_local#15214 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##changed#14572_local#15217 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##D_bucket#14536_prev#14582, ##D_bucket#14536_prev#14584, #D_bucket#14536, #G_H#14542, #G_L#14539, #bucket#14554, #changed#14572, #delta#14534, #hi#14557, #lo#14556, #start#14535, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Scalar{false, Bool}(false)
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_cb0047d883f2428090f2fdb655818f56(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v14 .= 0.0
        v14[] := v1[]
        v15 .= 0.0
        v15[] := v2[]
        v9 .= Inf
        v10 .= Inf
        for v33 = 1:v17
            for v34 = 1:v18
                let v35 = v0[v34,v33]
                    v9[v34,v33] <<Finch.initwrite(Inf)>>= v35
                    v10[v34,v33] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v35 >= v14[]),(v35 < v15[])),v35,Inf)
                end
            end
        end
        v11 .= Inf
        v12 .= Inf
        for v36 = 1:v17
            for v37 = 1:v18
                let v38 = v10[v37,v36]
                    v11[v37,v36] <<Finch.initwrite(Inf)>>= v38
                    if !isequal(v38,Inf)
                        for v39 = 1:v18
                            let v40 = v3[v39,v37]
                                if !isequal((v38 + v40),Inf)
                                    v12[v39,v36] <<min>>= (v38 + v40)
                                end
                            end
                        end
                    end
                end
            end
        end
        for v41 = 1:v17
            for v42 = 1:v18
                v0[v42,v41] <<min>>= v12[v42,v41]
            end
        end
        v16 .= false
        for v43 = 1:v17
            for v44 = 1:v18
                v16[] |= ifelse(!isequal(v12[v44,v43],Inf),!isequal(v0[v44,v43],v9[v44,v43]),false)
            end
        end
        v13 .= false
        v13[] := v16[]
        return v11,v4,v10,v5,v3,v6,v13,v7,v2,v1,v8,v0
    end
end)

# block kernel 15
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#14556 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#14536_prev#14582 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#14539 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#14536_prev#14584 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#14542 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#14554 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14534 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14535 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_prev#14573 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#14536 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#14583 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #D_reached#14558 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #changed#14572 :: FiberTensorFType(ElementLevelFType(fv=False)), ##lo#14556_local#15344 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#14557_local#15347 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##changed#14572_local#15350 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##D_bucket#14536_prev#14582, ##D_bucket#14536_prev#14584, #D_bucket#14536, #G_H#14542, #G_L#14539, #bucket#14554, #changed#14572, #delta#14534, #hi#14557, #lo#14556, #start#14535, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Scalar{0.0, Float64}(0.0)
        v17 = Finch.Scalar{false, Bool}(false)
        v18 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_ae139d1c538e4bc99485dcf557c8b605(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v15 .= 0.0
        v15[] := v1[]
        v16 .= 0.0
        v16[] := v2[]
        v10 .= Inf
        v11 .= Inf
        for v36 = 1:v18
            for v37 = 1:v19
                let v38 = v0[v37,v36]
                    v10[v37,v36] <<Finch.initwrite(Inf)>>= v38
                    v11[v37,v36] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v38 >= v15[]),(v38 < v16[])),v38,Inf)
                end
            end
        end
        v12 .= false
        for v39 = 1:v18
            for v40 = 1:v19
                let v41 = v11[v40,v39]
                    let v42 = v3[v40,v39]
                        if !isequal(!isequal(v42,v41),false)
                            v12[v40,v39] <<Finch.initwrite(false)>>= !isequal(v42,v41)
                        end
                    end
                end
            end
        end
        v13 .= Inf
        for v43 = 1:v18
            for v44 = 1:v19
                let v45 = v11[v44,v43]
                    let v46 = v12[v44,v43]
                        if v46
                            v3[v44,v43] := v45
                        end
                        if !isequal(v46,false)
                            if !isequal(v45,Inf)
                                for v47 = 1:v19
                                    let v48 = v4[v47,v44]
                                        if !isequal((ifelse(v46,0,Inf) + v45 + v48),Inf)
                                            v13[v47,v43] <<min>>= (ifelse(v46,0,Inf) + v45 + v48)
                                        end
                                    end
                                end
                            end
                        end
                    end
                end
            end
        end
        for v49 = 1:v18
            for v50 = 1:v19
                v0[v50,v49] <<min>>= v13[v50,v49]
            end
        end
        v17 .= false
        for v51 = 1:v18
            for v52 = 1:v19
                v17[] |= ifelse(!isequal(v13[v52,v51],Inf),!isequal(v0[v52,v51],v10[v52,v51]),false)
            end
        end
        v14 .= false
        v14[] := v17[]
        return v3,v5,v11,v6,v4,v7,v14,v8,v2,v1,v9,v0
    end
end)

# block kernel 16
# arguments: ##D_bucket#14536_prev#14584 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#14536 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#14542 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#14554 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#14535 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#14534 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#14539 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#14585 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #D_reached_heavy#14561 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #remaining#14555 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#14564 :: FiberTensorFType(ElementLevelFType(fv=False)), ##bucket#14554_local#15269 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64), ##start#14535_local#15272 :: LocalScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64), ##delta#14534_local#15275 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##remaining#14555_local#15278 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##D_bucket#14536_prev#14584, #D_bucket#14536, #G_H#14542, #G_L#14539, #bucket#14554, #condition#14564, #delta#14534, #start#14535, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Scalar{Inf, Float64}(Inf)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = 1
        v17 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_f9bc930a18974bde8bb2115860eb1371(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v21)
        v12 .= 0
        v12[] := v4[]
        v13 .= Inf
        v13[] := v5[]
        v14 .= 0.0
        v14[] := v6[]
        v8 .= false
        for v30 = 1:v16
            for v31 = 1:v17
                let v32 = v1[v31,v30]
                    let v33 = v0[v31,v30]
                        if !isequal(!isequal(v33,v32),false)
                            v8[v31,v30] <<Finch.initwrite(false)>>= !isequal(v33,v32)
                        end
                    end
                end
            end
        end
        v9 .= Inf
        for v34 = 1:v16
            for v35 = 1:v17
                let v36 = v1[v35,v34]
                    let v37 = v8[v35,v34]
                        if v37
                            v0[v35,v34] := v36
                        end
                        if !isequal(v37,false)
                            if !isequal(v36,Inf)
                                for v38 = 1:v21
                                    let v39 = v2[v38,v35]
                                        if !isequal((ifelse(v37,0,Inf) + v36 + v39),Inf)
                                            v9[v38,v34] <<min>>= (ifelse(v37,0,Inf) + v36 + v39)
                                        end
                                    end
                                end
                            end
                        end
                    end
                end
            end
        end
        for v40 = 1:v16
            for v41 = 1:v21
                v3[v41,v40] <<min>>= v9[v41,v40]
            end
        end
        v12[] += 1
        v15 .= 0
        for v42 = 1:v16
            for v43 = 1:v21
                let v44 = v3[v43,v42]
                    v15[] += Finch.and((v44 >= (v13[] + (v12[] * v14[]))),!isequal(v44,Inf))
                end
            end
        end
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= (v15[] > 0)
        v4 .= 0
        v4[] := v12[]
        return v0,v1,v2,v7,v4,v11,v6,v5,v3
    end
end)

# block kernel 17
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#14576 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #changed#14576, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_4ee6fad9c6e3464d9f6b0198bd89bc0f(v0,v1,v2)
        v2[] := true
        return v2,v0,v1
    end
end)

# block kernel 18
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#14586 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #changed#14576 :: FiberTensorFType(ElementLevelFType(fv=False)), ##changed#14576_local#15380 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: #D_prev#14586, #changed#14576, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = 1
        v7 = 1
    Finch.@finch_kernel function kernel_c08ae55169924d27a5996142b3e366e6(v0,v1,v2,v3,v4,v5,v6,v7)
        v2 .= Inf
        v3 .= Inf
        for v14 = 1:v6
            for v15 = 1:v7
                let v16 = v0[v15,v14]
                    v2[v15,v14] <<Finch.initwrite(Inf)>>= v16
                    if !isequal(v16,Inf)
                        for v17 = 1:v7
                            let v18 = v1[v17,v15]
                                if !isequal((v16 + v18),Inf)
                                    v3[v17,v14] <<min>>= (v16 + v18)
                                end
                            end
                        end
                    end
                end
            end
        end
        for v19 = 1:v6
            for v20 = 1:v7
                v0[v20,v19] <<min>>= v3[v20,v19]
            end
        end
        v5 .= false
        for v21 = 1:v6
            for v22 = 1:v7
                v5[] |= ifelse(!isequal(v3[v22,v21],Inf),!isequal(v0[v22,v21],v2[v22,v21]),false)
            end
        end
        v4 .= false
        v4[] := v5[]
        return v2,v4,v0,v3,v1
    end
end)

# block kernel 19
# arguments: D_new :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#14586 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#14587 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #changed#14576 :: FiberTensorFType(ElementLevelFType(fv=False)), ##changed#14576_local#15416 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: #D_prev#14586, #changed#14576, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = 1
        v8 = 1
    Finch.@finch_kernel function kernel_8bc21c4254b7433ba2b3b473ac48f17d(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v4 .= false
        for v17 = 1:v7
            for v18 = 1:v8
                let v19 = v2[v18,v17]
                    let v20 = v1[v18,v17]
                        let v21 = v0[v18,v17]
                            if !isequal(ifelse(!isequal(v21,Inf),!isequal(v20,v19),false),false)
                                v4[v18,v17] <<Finch.initwrite(false)>>= ifelse(!isequal(v21,Inf),!isequal(v20,v19),false)
                            end
                        end
                    end
                end
            end
        end
        v0 .= Inf
        for v22 = 1:v7
            for v23 = 1:v8
                let v24 = v2[v23,v22]
                    let v25 = v4[v23,v22]
                        if v25
                            v1[v23,v22] := v24
                        end
                        if !isequal(v25,false)
                            if !isequal(v24,Inf)
                                for v26 = 1:v8
                                    let v27 = v3[v26,v23]
                                        if !isequal((ifelse(v25,0,Inf) + v24 + v27),Inf)
                                            v0[v26,v22] <<min>>= (ifelse(v25,0,Inf) + v24 + v27)
                                        end
                                    end
                                end
                            end
                        end
                    end
                end
            end
        end
        for v28 = 1:v7
            for v29 = 1:v8
                v2[v29,v28] <<min>>= v0[v29,v28]
            end
        end
        v6 .= false
        for v30 = 1:v7
            for v31 = 1:v8
                v6[] |= ifelse(!isequal(v0[v31,v30],Inf),!isequal(v2[v31,v30],v1[v31,v30]),false)
            end
        end
        v5 .= false
        v5[] := v6[]
        return v1,v5,v2,v0,v3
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
glam_alloc_8(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), d1 * d2)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), zeros(Bool, d1 * d2), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_8 = glam_pool(typeof(glam_alloc_8(1, 1)))
glam_alloc_9(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), 0)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_9 = glam_pool(typeof(glam_alloc_9(1, 1)))

function multi_source_sssp(G, S)
    local D, _ok_14566, _condition_14567, __ok_14566_local_14628, _delta_14534, _start_14535, __start_14535_local_14645, _init_arg_14537, _init_arg_14538, _D_bucket_14536, _ok_14545, _condition_14565, __delta_14534_local_14680, __ok_14545_local_14683, _bucket_14546, _remaining_14547, _condition_14553, _lo_14548, _hi_14549, _changed_14568, _D_prev_14569, _D_reached_14550, __lo_14548_local_14804, __hi_14549_local_14807, __changed_14568_local_14810, __D_bucket_14536_prev_14580, _active_14581, __lo_14548_local_14900, __hi_14549_local_14903, __changed_14568_local_14906, __bucket_14546_local_14833, __start_14535_local_14836, __delta_14534_local_14839, __remaining_14547_local_14842, _G_L_14539, _G_H_14542, _bucket_14554, _remaining_14555, _condition_14564, __delta_14534_local_14738, _lo_14556, _hi_14557, _changed_14572, _D_prev_14573, __D_bucket_14536_prev_14582, _D_reached_14558, __lo_14556_local_14990, __hi_14557_local_14993, __changed_14572_local_14996, _active_14583, __lo_14556_local_15113, __hi_14557_local_15116, __changed_14572_local_15119, __D_bucket_14536_prev_14584, _D_reached_heavy_14561, __bucket_14554_local_15042, __start_14535_local_15045, __delta_14534_local_15048, __remaining_14555_local_15051, __lo_14556_local_15211, __hi_14557_local_15214, __changed_14572_local_15217, __lo_14556_local_15344, __hi_14557_local_15347, __changed_14572_local_15350, _active_14585, __bucket_14554_local_15269, __start_14535_local_15272, __delta_14534_local_15275, __remaining_14555_local_15278, _changed_14576, _D_prev_14586, D_new, __changed_14576_local_15380, _active_14587, __changed_14576_local_15416
    glam_args = (G, S, )
    D = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(S, 0), finch_size(S, 1), ))
    _ok_14566 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _condition_14567 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    __ok_14566_local_14628 = Finch.Scalar{true, Bool}(true)
    (_condition_14567, D, G, ) = kernel_4de89b980d274a38be6a34528a47ec2f(S, G, D, _ok_14566, _condition_14567, __ok_14566_local_14628, finch_size(S, 0), finch_size(S, 1), finch_size(G, 0), finch_size(G, 1))
    __ok_14566_local_14628 = glam_release!(__ok_14566_local_14628, glam_args)
    _ok_14566 = glam_release!(_ok_14566, glam_args)
    if _condition_14567[]
        _condition_14567 = glam_release!(_condition_14567, glam_args)
        _delta_14534 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _start_14535 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
        __start_14535_local_14645 = Finch.Scalar{Inf, Float64}(Inf)
        (_delta_14534, _start_14535, D, G, ) = kernel_69aa36f6796e4438a0dd45e69a791650(D, G, _delta_14534, _start_14535, __start_14535_local_14645, finch_size(D, 0), finch_size(D, 1))
        __start_14535_local_14645 = glam_release!(__start_14535_local_14645, glam_args)
        _init_arg_14537 = glam_size(D, 0)
        _init_arg_14538 = glam_size(D, 1)
        _D_bucket_14536 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_14537[]) * Int(_init_arg_14538[]))), Int(_init_arg_14538[])), Int(_init_arg_14537[])))
        _init_arg_14537 = glam_release!(_init_arg_14537, glam_args)
        _init_arg_14538 = glam_release!(_init_arg_14538, glam_args)
        _ok_14545 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _condition_14565 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        __delta_14534_local_14680 = Finch.Scalar{0.0, Float64}(0.0)
        __ok_14545_local_14683 = Finch.Scalar{true, Bool}(true)
        (_D_bucket_14536, _condition_14565, _delta_14534, _start_14535, D, G, ) = kernel_64eafe81d200403da00c8ebc0e90c000(G, _delta_14534, _D_bucket_14536, _start_14535, D, _ok_14545, _condition_14565, __delta_14534_local_14680, __ok_14545_local_14683, finch_size(G, 0), finch_size(G, 1))
        __delta_14534_local_14680 = glam_release!(__delta_14534_local_14680, glam_args)
        __ok_14545_local_14683 = glam_release!(__ok_14545_local_14683, glam_args)
        _ok_14545 = glam_release!(_ok_14545, glam_args)
        if _condition_14565[]
            _condition_14565 = glam_release!(_condition_14565, glam_args)
            _bucket_14546 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _remaining_14547 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _condition_14553 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_bucket_14546, _condition_14553, _delta_14534, _start_14535, D, G, ) = kernel_c8d08442a65a4408aa39ea5e6ace5a75(_delta_14534, _start_14535, D, G, _bucket_14546, _remaining_14547, _condition_14553)
            _D_bucket_14536 = glam_release!(_D_bucket_14536, glam_args)
            _remaining_14547 = glam_release!(_remaining_14547, glam_args)
            while _condition_14553[]
                _condition_14553 = glam_release!(_condition_14553, glam_args)
                _lo_14548 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_14549 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _changed_14568 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_bucket_14546, _changed_14568, _delta_14534, _hi_14549, _lo_14548, _start_14535, D, G, ) = kernel_2d037d50a23b46efae18c37179baeadb(_start_14535, _bucket_14546, _delta_14534, D, G, _lo_14548, _hi_14549, _changed_14568)
                while _changed_14568[]
                    _changed_14568 = glam_release!(_changed_14568, glam_args)
                    _D_prev_14569 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                    _D_bucket_14536 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                    _D_reached_14550 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), finch_size(D, 1), ))
                    _changed_14568 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __lo_14548_local_14804 = Finch.Scalar{0.0, Float64}(0.0)
                    __hi_14549_local_14807 = Finch.Scalar{0.0, Float64}(0.0)
                    __changed_14568_local_14810 = Finch.Scalar{false, Bool}(false)
                    (__D_bucket_14536_prev_14580, _bucket_14546, _changed_14568, _delta_14534, _hi_14549, _lo_14548, _start_14535, D, G, ) = kernel_207491018b134ee4bd23779a19e3939c(D, _lo_14548, _hi_14549, G, _bucket_14546, _delta_14534, _start_14535, _D_prev_14569, _D_bucket_14536, _D_reached_14550, _changed_14568, __lo_14548_local_14804, __hi_14549_local_14807, __changed_14568_local_14810, finch_size(D, 0), finch_size(D, 1))
                    __changed_14568_local_14810 = glam_release!(__changed_14568_local_14810, glam_args)
                    __hi_14549_local_14807 = glam_release!(__hi_14549_local_14807, glam_args)
                    __lo_14548_local_14804 = glam_release!(__lo_14548_local_14804, glam_args)
                    _D_prev_14569 = glam_release!(_D_prev_14569, glam_args)
                    _D_reached_14550 = glam_release!(_D_reached_14550, glam_args)
                    while _changed_14568[]
                        _changed_14568 = glam_release!(_changed_14568, glam_args)
                        _D_prev_14569 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                        _D_bucket_14536 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                        _active_14581 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(D, 0), finch_size(D, 1), ))
                        _D_reached_14550 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), finch_size(D, 1), ))
                        _changed_14568 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __lo_14548_local_14900 = Finch.Scalar{0.0, Float64}(0.0)
                        __hi_14549_local_14903 = Finch.Scalar{0.0, Float64}(0.0)
                        __changed_14568_local_14906 = Finch.Scalar{false, Bool}(false)
                        (__D_bucket_14536_prev_14580, _bucket_14546, _changed_14568, _delta_14534, _hi_14549, _lo_14548, _start_14535, D, G, ) = kernel_cf90411454984b21804deb101ed704f5(D, _lo_14548, _hi_14549, __D_bucket_14536_prev_14580, G, _bucket_14546, _delta_14534, _start_14535, _D_prev_14569, _D_bucket_14536, _active_14581, _D_reached_14550, _changed_14568, __lo_14548_local_14900, __hi_14549_local_14903, __changed_14568_local_14906, finch_size(D, 0), finch_size(D, 1))
                        __changed_14568_local_14906 = glam_release!(__changed_14568_local_14906, glam_args)
                        __hi_14549_local_14903 = glam_release!(__hi_14549_local_14903, glam_args)
                        __lo_14548_local_14900 = glam_release!(__lo_14548_local_14900, glam_args)
                        _D_bucket_14536 = glam_release!(_D_bucket_14536, glam_args)
                        _D_prev_14569 = glam_release!(_D_prev_14569, glam_args)
                        _D_reached_14550 = glam_release!(_D_reached_14550, glam_args)
                        _active_14581 = glam_release!(_active_14581, glam_args)
                    end
                    _changed_14568 = glam_release!(_changed_14568, glam_args)
                    break
                end
                _changed_14568 = glam_release!(_changed_14568, glam_args)
                _remaining_14547 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _condition_14553 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __bucket_14546_local_14833 = Finch.Scalar{0, Int64}(0)
                __start_14535_local_14836 = Finch.Scalar{Inf, Float64}(Inf)
                __delta_14534_local_14839 = Finch.Scalar{0.0, Float64}(0.0)
                __remaining_14547_local_14842 = Finch.Scalar{0, Int64}(0)
                (_bucket_14546, _condition_14553, _delta_14534, _start_14535, D, G, ) = kernel_222a335c601140fdbf0f8151f6dbe346(_bucket_14546, D, _start_14535, _delta_14534, G, _remaining_14547, _condition_14553, __bucket_14546_local_14833, __start_14535_local_14836, __delta_14534_local_14839, __remaining_14547_local_14842, finch_size(D, 0), finch_size(D, 1))
                __bucket_14546_local_14833 = glam_release!(__bucket_14546_local_14833, glam_args)
                __delta_14534_local_14839 = glam_release!(__delta_14534_local_14839, glam_args)
                __remaining_14547_local_14842 = glam_release!(__remaining_14547_local_14842, glam_args)
                __start_14535_local_14836 = glam_release!(__start_14535_local_14836, glam_args)
                _hi_14549 = glam_release!(_hi_14549, glam_args)
                _lo_14548 = glam_release!(_lo_14548, glam_args)
                _remaining_14547 = glam_release!(_remaining_14547, glam_args)
            end
            _condition_14553 = glam_release!(_condition_14553, glam_args)
            _bucket_14546 = glam_release!(_bucket_14546, glam_args)
            _delta_14534 = glam_release!(_delta_14534, glam_args)
            _start_14535 = glam_release!(_start_14535, glam_args)
        else
            _condition_14565 = glam_release!(_condition_14565, glam_args)
            _G_L_14539 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(G, 0), finch_size(G, 1), ))
            _G_H_14542 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(G, 0), finch_size(G, 1), ))
            _bucket_14554 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _remaining_14555 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _condition_14564 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            __delta_14534_local_14738 = Finch.Scalar{0.0, Float64}(0.0)
            (_D_bucket_14536, _G_H_14542, _G_L_14539, _bucket_14554, _condition_14564, _delta_14534, _start_14535, D, ) = kernel_cd946ac29b0c41429ce4c9dee485469f(_delta_14534, G, _D_bucket_14536, _start_14535, D, _G_L_14539, _G_H_14542, _bucket_14554, _remaining_14555, _condition_14564, __delta_14534_local_14738, finch_size(G, 0), finch_size(G, 1))
            __delta_14534_local_14738 = glam_release!(__delta_14534_local_14738, glam_args)
            _remaining_14555 = glam_release!(_remaining_14555, glam_args)
            while _condition_14564[]
                _condition_14564 = glam_release!(_condition_14564, glam_args)
                _lo_14556 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_14557 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _changed_14572 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_D_bucket_14536, _G_H_14542, _G_L_14539, _bucket_14554, _changed_14572, _delta_14534, _hi_14557, _lo_14556, _start_14535, D, ) = kernel_919dab0e2a7c4eff92bb993168936593(_start_14535, _bucket_14554, _delta_14534, _D_bucket_14536, _G_H_14542, _G_L_14539, D, _lo_14556, _hi_14557, _changed_14572)
                while _changed_14572[]
                    _changed_14572 = glam_release!(_changed_14572, glam_args)
                    _D_bucket_14536 = glam_release!(_D_bucket_14536, glam_args)
                    _D_prev_14573 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                    _D_bucket_14536 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                    __D_bucket_14536_prev_14582 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                    _D_reached_14558 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), finch_size(D, 1), ))
                    _changed_14572 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __lo_14556_local_14990 = Finch.Scalar{0.0, Float64}(0.0)
                    __hi_14557_local_14993 = Finch.Scalar{0.0, Float64}(0.0)
                    __changed_14572_local_14996 = Finch.Scalar{false, Bool}(false)
                    (__D_bucket_14536_prev_14582, _D_bucket_14536, _G_H_14542, _G_L_14539, _bucket_14554, _changed_14572, _delta_14534, _hi_14557, _lo_14556, _start_14535, D, ) = kernel_889a7ddd356a4e718b7b59dec852dee7(D, _lo_14556, _hi_14557, _G_L_14539, _G_H_14542, _bucket_14554, _delta_14534, _start_14535, _D_prev_14573, _D_bucket_14536, __D_bucket_14536_prev_14582, _D_reached_14558, _changed_14572, __lo_14556_local_14990, __hi_14557_local_14993, __changed_14572_local_14996, finch_size(D, 0), finch_size(D, 1))
                    __changed_14572_local_14996 = glam_release!(__changed_14572_local_14996, glam_args)
                    __hi_14557_local_14993 = glam_release!(__hi_14557_local_14993, glam_args)
                    __lo_14556_local_14990 = glam_release!(__lo_14556_local_14990, glam_args)
                    _D_prev_14573 = glam_release!(_D_prev_14573, glam_args)
                    _D_reached_14558 = glam_release!(_D_reached_14558, glam_args)
                    while _changed_14572[]
                        _changed_14572 = glam_release!(_changed_14572, glam_args)
                        _D_bucket_14536 = glam_release!(_D_bucket_14536, glam_args)
                        _D_prev_14573 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                        _D_bucket_14536 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                        _active_14583 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(D, 0), finch_size(D, 1), ))
                        _D_reached_14558 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), finch_size(D, 1), ))
                        _changed_14572 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __lo_14556_local_15113 = Finch.Scalar{0.0, Float64}(0.0)
                        __hi_14557_local_15116 = Finch.Scalar{0.0, Float64}(0.0)
                        __changed_14572_local_15119 = Finch.Scalar{false, Bool}(false)
                        (__D_bucket_14536_prev_14582, _D_bucket_14536, _G_H_14542, _G_L_14539, _bucket_14554, _changed_14572, _delta_14534, _hi_14557, _lo_14556, _start_14535, D, ) = kernel_9048abdfba514fd3a468630fe0d0219b(D, _lo_14556, _hi_14557, __D_bucket_14536_prev_14582, _G_L_14539, _G_H_14542, _bucket_14554, _delta_14534, _start_14535, _D_prev_14573, _D_bucket_14536, _active_14583, _D_reached_14558, _changed_14572, __lo_14556_local_15113, __hi_14557_local_15116, __changed_14572_local_15119, finch_size(D, 0), finch_size(D, 1))
                        __changed_14572_local_15119 = glam_release!(__changed_14572_local_15119, glam_args)
                        __hi_14557_local_15116 = glam_release!(__hi_14557_local_15116, glam_args)
                        __lo_14556_local_15113 = glam_release!(__lo_14556_local_15113, glam_args)
                        _D_prev_14573 = glam_release!(_D_prev_14573, glam_args)
                        _D_reached_14558 = glam_release!(_D_reached_14558, glam_args)
                        _active_14583 = glam_release!(_active_14583, glam_args)
                    end
                    _changed_14572 = glam_release!(_changed_14572, glam_args)
                    break
                end
                _changed_14572 = glam_release!(_changed_14572, glam_args)
                __D_bucket_14536_prev_14584 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_14536, 0), finch_size(_D_bucket_14536, 1), ))
                _D_reached_heavy_14561 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_14536, 0), finch_size(_G_H_14542, 1), ))
                _remaining_14555 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _condition_14564 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __bucket_14554_local_15042 = Finch.Scalar{0, Int64}(0)
                __start_14535_local_15045 = Finch.Scalar{Inf, Float64}(Inf)
                __delta_14534_local_15048 = Finch.Scalar{0.0, Float64}(0.0)
                __remaining_14555_local_15051 = Finch.Scalar{0, Int64}(0)
                (__D_bucket_14536_prev_14584, _D_bucket_14536, _G_H_14542, _G_L_14539, _bucket_14554, _condition_14564, _delta_14534, _start_14535, D, ) = kernel_b43d8f313bf349d69e5d77acd30dc7aa(_D_bucket_14536, _G_H_14542, D, _bucket_14554, _start_14535, _delta_14534, _G_L_14539, __D_bucket_14536_prev_14584, _D_reached_heavy_14561, _remaining_14555, _condition_14564, __bucket_14554_local_15042, __start_14535_local_15045, __delta_14534_local_15048, __remaining_14555_local_15051, finch_size(_D_bucket_14536, 0), finch_size(_D_bucket_14536, 1), finch_size(_G_H_14542, 1))
                __bucket_14554_local_15042 = glam_release!(__bucket_14554_local_15042, glam_args)
                __delta_14534_local_15048 = glam_release!(__delta_14534_local_15048, glam_args)
                __remaining_14555_local_15051 = glam_release!(__remaining_14555_local_15051, glam_args)
                __start_14535_local_15045 = glam_release!(__start_14535_local_15045, glam_args)
                _D_reached_heavy_14561 = glam_release!(_D_reached_heavy_14561, glam_args)
                _hi_14557 = glam_release!(_hi_14557, glam_args)
                _lo_14556 = glam_release!(_lo_14556, glam_args)
                _remaining_14555 = glam_release!(_remaining_14555, glam_args)
                while _condition_14564[]
                    _condition_14564 = glam_release!(_condition_14564, glam_args)
                    _lo_14556 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _hi_14557 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _changed_14572 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_bucket_14536_prev_14584, _D_bucket_14536, _G_H_14542, _G_L_14539, _bucket_14554, _changed_14572, _delta_14534, _hi_14557, _lo_14556, _start_14535, D, ) = kernel_5c6859a0b4204baab0478afafadd1aaf(_start_14535, _bucket_14554, _delta_14534, __D_bucket_14536_prev_14584, _D_bucket_14536, _G_H_14542, _G_L_14539, D, _lo_14556, _hi_14557, _changed_14572)
                    while _changed_14572[]
                        _changed_14572 = glam_release!(_changed_14572, glam_args)
                        _D_bucket_14536 = glam_release!(_D_bucket_14536, glam_args)
                        _D_prev_14573 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                        _D_bucket_14536 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                        __D_bucket_14536_prev_14582 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                        _D_reached_14558 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), finch_size(D, 1), ))
                        _changed_14572 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __lo_14556_local_15211 = Finch.Scalar{0.0, Float64}(0.0)
                        __hi_14557_local_15214 = Finch.Scalar{0.0, Float64}(0.0)
                        __changed_14572_local_15217 = Finch.Scalar{false, Bool}(false)
                        (__D_bucket_14536_prev_14582, __D_bucket_14536_prev_14584, _D_bucket_14536, _G_H_14542, _G_L_14539, _bucket_14554, _changed_14572, _delta_14534, _hi_14557, _lo_14556, _start_14535, D, ) = kernel_cb0047d883f2428090f2fdb655818f56(D, _lo_14556, _hi_14557, _G_L_14539, __D_bucket_14536_prev_14584, _G_H_14542, _bucket_14554, _delta_14534, _start_14535, _D_prev_14573, _D_bucket_14536, __D_bucket_14536_prev_14582, _D_reached_14558, _changed_14572, __lo_14556_local_15211, __hi_14557_local_15214, __changed_14572_local_15217, finch_size(D, 0), finch_size(D, 1))
                        __changed_14572_local_15217 = glam_release!(__changed_14572_local_15217, glam_args)
                        __hi_14557_local_15214 = glam_release!(__hi_14557_local_15214, glam_args)
                        __lo_14556_local_15211 = glam_release!(__lo_14556_local_15211, glam_args)
                        _D_prev_14573 = glam_release!(_D_prev_14573, glam_args)
                        _D_reached_14558 = glam_release!(_D_reached_14558, glam_args)
                        while _changed_14572[]
                            _changed_14572 = glam_release!(_changed_14572, glam_args)
                            _D_bucket_14536 = glam_release!(_D_bucket_14536, glam_args)
                            _D_prev_14573 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                            _D_bucket_14536 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                            _active_14583 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(D, 0), finch_size(D, 1), ))
                            _D_reached_14558 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), finch_size(D, 1), ))
                            _changed_14572 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            __lo_14556_local_15344 = Finch.Scalar{0.0, Float64}(0.0)
                            __hi_14557_local_15347 = Finch.Scalar{0.0, Float64}(0.0)
                            __changed_14572_local_15350 = Finch.Scalar{false, Bool}(false)
                            (__D_bucket_14536_prev_14582, __D_bucket_14536_prev_14584, _D_bucket_14536, _G_H_14542, _G_L_14539, _bucket_14554, _changed_14572, _delta_14534, _hi_14557, _lo_14556, _start_14535, D, ) = kernel_ae139d1c538e4bc99485dcf557c8b605(D, _lo_14556, _hi_14557, __D_bucket_14536_prev_14582, _G_L_14539, __D_bucket_14536_prev_14584, _G_H_14542, _bucket_14554, _delta_14534, _start_14535, _D_prev_14573, _D_bucket_14536, _active_14583, _D_reached_14558, _changed_14572, __lo_14556_local_15344, __hi_14557_local_15347, __changed_14572_local_15350, finch_size(D, 0), finch_size(D, 1))
                            __changed_14572_local_15350 = glam_release!(__changed_14572_local_15350, glam_args)
                            __hi_14557_local_15347 = glam_release!(__hi_14557_local_15347, glam_args)
                            __lo_14556_local_15344 = glam_release!(__lo_14556_local_15344, glam_args)
                            _D_prev_14573 = glam_release!(_D_prev_14573, glam_args)
                            _D_reached_14558 = glam_release!(_D_reached_14558, glam_args)
                            _active_14583 = glam_release!(_active_14583, glam_args)
                        end
                        _changed_14572 = glam_release!(_changed_14572, glam_args)
                        break
                    end
                    _changed_14572 = glam_release!(_changed_14572, glam_args)
                    _active_14585 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(__D_bucket_14536_prev_14584, 0), finch_size(__D_bucket_14536_prev_14584, 1), ))
                    _D_reached_heavy_14561 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_bucket_14536_prev_14584, 0), finch_size(_G_H_14542, 1), ))
                    _remaining_14555 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _condition_14564 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __bucket_14554_local_15269 = Finch.Scalar{0, Int64}(0)
                    __start_14535_local_15272 = Finch.Scalar{Inf, Float64}(Inf)
                    __delta_14534_local_15275 = Finch.Scalar{0.0, Float64}(0.0)
                    __remaining_14555_local_15278 = Finch.Scalar{0, Int64}(0)
                    (__D_bucket_14536_prev_14584, _D_bucket_14536, _G_H_14542, _G_L_14539, _bucket_14554, _condition_14564, _delta_14534, _start_14535, D, ) = kernel_f9bc930a18974bde8bb2115860eb1371(__D_bucket_14536_prev_14584, _D_bucket_14536, _G_H_14542, D, _bucket_14554, _start_14535, _delta_14534, _G_L_14539, _active_14585, _D_reached_heavy_14561, _remaining_14555, _condition_14564, __bucket_14554_local_15269, __start_14535_local_15272, __delta_14534_local_15275, __remaining_14555_local_15278, finch_size(__D_bucket_14536_prev_14584, 0), finch_size(__D_bucket_14536_prev_14584, 1), finch_size(_G_H_14542, 1))
                    __bucket_14554_local_15269 = glam_release!(__bucket_14554_local_15269, glam_args)
                    __delta_14534_local_15275 = glam_release!(__delta_14534_local_15275, glam_args)
                    __remaining_14555_local_15278 = glam_release!(__remaining_14555_local_15278, glam_args)
                    __start_14535_local_15272 = glam_release!(__start_14535_local_15272, glam_args)
                    _D_reached_heavy_14561 = glam_release!(_D_reached_heavy_14561, glam_args)
                    _active_14585 = glam_release!(_active_14585, glam_args)
                    _hi_14557 = glam_release!(_hi_14557, glam_args)
                    _lo_14556 = glam_release!(_lo_14556, glam_args)
                    _remaining_14555 = glam_release!(_remaining_14555, glam_args)
                end
                _condition_14564 = glam_release!(_condition_14564, glam_args)
                break
            end
            _condition_14564 = glam_release!(_condition_14564, glam_args)
            _D_bucket_14536 = glam_release!(_D_bucket_14536, glam_args)
            _G_H_14542 = glam_release!(_G_H_14542, glam_args)
            _G_L_14539 = glam_release!(_G_L_14539, glam_args)
            _bucket_14554 = glam_release!(_bucket_14554, glam_args)
            _delta_14534 = glam_release!(_delta_14534, glam_args)
            _start_14535 = glam_release!(_start_14535, glam_args)
        end
    else
        _condition_14567 = glam_release!(_condition_14567, glam_args)
        _changed_14576 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_changed_14576, D, G, ) = kernel_4ee6fad9c6e3464d9f6b0198bd89bc0f(D, G, _changed_14576)
        while _changed_14576[]
            _changed_14576 = glam_release!(_changed_14576, glam_args)
            _D_prev_14586 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
            D_new = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), finch_size(D, 1), ))
            _changed_14576 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            __changed_14576_local_15380 = Finch.Scalar{false, Bool}(false)
            (_D_prev_14586, _changed_14576, D, D_new, G, ) = kernel_c08ae55169924d27a5996142b3e366e6(D, G, _D_prev_14586, D_new, _changed_14576, __changed_14576_local_15380, finch_size(D, 0), finch_size(D, 1))
            __changed_14576_local_15380 = glam_release!(__changed_14576_local_15380, glam_args)
            while _changed_14576[]
                _changed_14576 = glam_release!(_changed_14576, glam_args)
                _active_14587 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(D_new, 0), finch_size(D_new, 1), ))
                _changed_14576 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __changed_14576_local_15416 = Finch.Scalar{false, Bool}(false)
                (_D_prev_14586, _changed_14576, D, D_new, G, ) = kernel_8bc21c4254b7433ba2b3b473ac48f17d(D_new, _D_prev_14586, D, G, _active_14587, _changed_14576, __changed_14576_local_15416, finch_size(D_new, 0), finch_size(D_new, 1))
                __changed_14576_local_15416 = glam_release!(__changed_14576_local_15416, glam_args)
                _active_14587 = glam_release!(_active_14587, glam_args)
            end
            _changed_14576 = glam_release!(_changed_14576, glam_args)
            break
        end
        _changed_14576 = glam_release!(_changed_14576, glam_args)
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
