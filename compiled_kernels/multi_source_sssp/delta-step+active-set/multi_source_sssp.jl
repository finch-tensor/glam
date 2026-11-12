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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #ok#17432 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#17433 :: FiberTensorFType(ElementLevelFType(fv=False)), ##ok#17432_local#17494 :: LocalScalarFType(_fill_value=StaticFill(np.True_), _element_type=finch.bool)
# produces: #condition#17433, D, G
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
    Finch.@finch_kernel function kernel_c5e238d05e404560947d22deaf717ff0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#17400 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17401 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##start#17401_local#17511 :: LocalScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: #delta#17400, #start#17401, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v4 = Finch.Scalar{Inf, Float64}(Inf)
        v5 = 1
        v6 = 1
    Finch.@finch_kernel function kernel_6d17fb79ac8b44d3a09f4e6462d6dd0f(v0,v1,v2,v3,v4,v5,v6)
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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#17400 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#17402 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #start#17401 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #ok#17411 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#17431 :: FiberTensorFType(ElementLevelFType(fv=False)), ##delta#17400_local#17546 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##ok#17411_local#17549 :: LocalScalarFType(_fill_value=StaticFill(np.True_), _element_type=finch.bool)
# produces: #D_bucket#17402, #condition#17431, #delta#17400, #start#17401, D, G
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
    Finch.@finch_kernel function kernel_43649c18f18045358ba117bb370ef02c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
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
# arguments: #delta#17400 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17401 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#17412 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#17413 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#17419 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #bucket#17412, #condition#17419, #delta#17400, #start#17401, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_971f9d43cb1849b7a38a9538dd80417c(v0,v1,v2,v3,v4,v5,v6)
        v4[] := 0
        v5[] := 1
        v6 .= false
        v6[] <<Finch.initwrite(false)>>= (v5[] > 0)
        return v4,v6,v0,v1,v2,v3
    end
end)

# block kernel 4
# arguments: #start#17401 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#17412 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17400 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#17414 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#17415 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #changed#17434 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #bucket#17412, #changed#17434, #delta#17400, #hi#17415, #lo#17414, #start#17401, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_a218e4e6cbe44191838bbd54b3c30e05(v0,v1,v2,v3,v4,v5,v6,v7)
        v5[] := (v0[] + (v1[] * v2[]))
        v6[] := (v0[] + ((v1[] + 1) * v2[]))
        v7[] := true
        return v1,v7,v2,v6,v5,v0,v3,v4
    end
end)

# block kernel 5
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#17414 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#17415 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#17412 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17400 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17401 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_prev#17435 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#17402 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#17416 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #changed#17434 :: FiberTensorFType(ElementLevelFType(fv=False)), ##lo#17414_local#17670 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#17415_local#17673 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##changed#17434_local#17676 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##D_bucket#17402_prev#17446, #bucket#17412, #changed#17434, #delta#17400, #hi#17415, #lo#17414, #start#17401, D, G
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
    Finch.@finch_kernel function kernel_b2f4fd84cd1943f48d31e9c7cac11097(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#17414 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#17415 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#17402_prev#17446 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#17412 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17400 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17401 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_prev#17435 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#17402 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#17447 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #D_reached#17416 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #changed#17434 :: FiberTensorFType(ElementLevelFType(fv=False)), ##lo#17414_local#17766 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#17415_local#17769 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##changed#17434_local#17772 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##D_bucket#17402_prev#17446, #bucket#17412, #changed#17434, #delta#17400, #hi#17415, #lo#17414, #start#17401, D, G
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
    Finch.@finch_kernel function kernel_8a026da659084f3ca3ea98bde90ebadb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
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
# arguments: #bucket#17412 :: FiberTensorFType(ElementLevelFType(fv=0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #start#17401 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#17400 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #remaining#17413 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#17419 :: FiberTensorFType(ElementLevelFType(fv=False)), ##bucket#17412_local#17699 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64), ##start#17401_local#17702 :: LocalScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64), ##delta#17400_local#17705 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##remaining#17413_local#17708 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: #bucket#17412, #condition#17419, #delta#17400, #start#17401, D, G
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
    Finch.@finch_kernel function kernel_bb63456247c84948bda3f25b66ce249b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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
# arguments: #delta#17400 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#17402 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #start#17401 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#17405 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#17408 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#17420 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#17421 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#17430 :: FiberTensorFType(ElementLevelFType(fv=False)), ##delta#17400_local#17604 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: #D_bucket#17402, #G_H#17408, #G_L#17405, #bucket#17420, #condition#17430, #delta#17400, #start#17401, D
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
    Finch.@finch_kernel function kernel_da3b4c5c23394a6da3290fe05f5386b8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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
# arguments: #start#17401 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#17420 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17400 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#17402 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#17408 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#17405 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#17422 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#17423 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #changed#17438 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#17402, #G_H#17408, #G_L#17405, #bucket#17420, #changed#17438, #delta#17400, #hi#17423, #lo#17422, #start#17401, D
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
    Finch.@finch_kernel function kernel_974967e0bc9f4191b3969617b0bc5ac4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v7[] := (v0[] + (v1[] * v2[]))
        v8[] := (v0[] + ((v1[] + 1) * v2[]))
        v9[] := true
        return v3,v4,v5,v1,v9,v2,v8,v7,v0,v6
    end
end)

# block kernel 10
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#17422 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#17423 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#17405 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#17408 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#17420 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17400 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17401 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_prev#17439 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#17402 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#17402_prev#17448 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#17424 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #changed#17438 :: FiberTensorFType(ElementLevelFType(fv=False)), ##lo#17422_local#17856 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#17423_local#17859 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##changed#17438_local#17862 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##D_bucket#17402_prev#17448, #D_bucket#17402, #G_H#17408, #G_L#17405, #bucket#17420, #changed#17438, #delta#17400, #hi#17423, #lo#17422, #start#17401, D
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
    Finch.@finch_kernel function kernel_ed4d6f3622134c9bab98d23b4fd89617(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#17422 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#17423 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#17402_prev#17448 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#17405 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#17408 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#17420 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17400 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17401 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_prev#17439 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#17402 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#17449 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #D_reached#17424 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #changed#17438 :: FiberTensorFType(ElementLevelFType(fv=False)), ##lo#17422_local#17979 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#17423_local#17982 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##changed#17438_local#17985 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##D_bucket#17402_prev#17448, #D_bucket#17402, #G_H#17408, #G_L#17405, #bucket#17420, #changed#17438, #delta#17400, #hi#17423, #lo#17422, #start#17401, D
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
    Finch.@finch_kernel function kernel_762a858fa35c4d8ab306c57fac2f8450(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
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
# arguments: #D_bucket#17402 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#17408 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#17420 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#17401 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#17400 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#17405 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#17402_prev#17450 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#17427 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #remaining#17421 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#17430 :: FiberTensorFType(ElementLevelFType(fv=False)), ##bucket#17420_local#17908 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64), ##start#17401_local#17911 :: LocalScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64), ##delta#17400_local#17914 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##remaining#17421_local#17917 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##D_bucket#17402_prev#17450, #D_bucket#17402, #G_H#17408, #G_L#17405, #bucket#17420, #condition#17430, #delta#17400, #start#17401, D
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
    Finch.@finch_kernel function kernel_65d406b5364a4e30a3df679e9cbadd21(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18)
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
# arguments: #start#17401 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#17420 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17400 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#17402_prev#17450 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#17402 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#17408 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#17405 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#17422 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#17423 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #changed#17438 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#17402_prev#17450, #D_bucket#17402, #G_H#17408, #G_L#17405, #bucket#17420, #changed#17438, #delta#17400, #hi#17423, #lo#17422, #start#17401, D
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
    Finch.@finch_kernel function kernel_1b6f57ad67364578ab631299a3206931(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v8[] := (v0[] + (v1[] * v2[]))
        v9[] := (v0[] + ((v1[] + 1) * v2[]))
        v10[] := true
        return v3,v4,v5,v6,v1,v10,v2,v9,v8,v0,v7
    end
end)

# block kernel 14
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#17422 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#17423 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#17405 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#17402_prev#17450 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#17408 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#17420 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17400 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17401 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_prev#17439 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#17402 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#17402_prev#17448 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#17424 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #changed#17438 :: FiberTensorFType(ElementLevelFType(fv=False)), ##lo#17422_local#18077 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#17423_local#18080 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##changed#17438_local#18083 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##D_bucket#17402_prev#17448, ##D_bucket#17402_prev#17450, #D_bucket#17402, #G_H#17408, #G_L#17405, #bucket#17420, #changed#17438, #delta#17400, #hi#17423, #lo#17422, #start#17401, D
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
    Finch.@finch_kernel function kernel_d785c138ffd0442c817f34b297bef099(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#17422 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#17423 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#17402_prev#17448 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#17405 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#17402_prev#17450 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#17408 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#17420 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17400 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17401 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_prev#17439 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#17402 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#17449 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #D_reached#17424 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #changed#17438 :: FiberTensorFType(ElementLevelFType(fv=False)), ##lo#17422_local#18210 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#17423_local#18213 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##changed#17438_local#18216 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##D_bucket#17402_prev#17448, ##D_bucket#17402_prev#17450, #D_bucket#17402, #G_H#17408, #G_L#17405, #bucket#17420, #changed#17438, #delta#17400, #hi#17423, #lo#17422, #start#17401, D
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
    Finch.@finch_kernel function kernel_2b39007287b84542a40fcf7a92a163b8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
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
# arguments: ##D_bucket#17402_prev#17450 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#17402 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#17408 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#17420 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#17401 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#17400 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#17405 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#17451 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #D_reached_heavy#17427 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #remaining#17421 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#17430 :: FiberTensorFType(ElementLevelFType(fv=False)), ##bucket#17420_local#18135 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64), ##start#17401_local#18138 :: LocalScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64), ##delta#17400_local#18141 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##remaining#17421_local#18144 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##D_bucket#17402_prev#17450, #D_bucket#17402, #G_H#17408, #G_L#17405, #bucket#17420, #condition#17430, #delta#17400, #start#17401, D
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
    Finch.@finch_kernel function kernel_7d5dcbe8f5bb47d0b97a0330df540f26(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v21)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#17442 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #changed#17442, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_ffebe54004df4b2981bec6216d00b594(v0,v1,v2)
        v2[] := true
        return v2,v0,v1
    end
end)

# block kernel 18
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #changed#17442 :: FiberTensorFType(ElementLevelFType(fv=False)), ##changed#17442_local#18246 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: #D_prev#17452, #changed#17442, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = 1
        v7 = 1
    Finch.@finch_kernel function kernel_846501c7b6ad4fd689fbf6e7ba2aba13(v0,v1,v2,v3,v4,v5,v6,v7)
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
# arguments: D_new :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#17453 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #changed#17442 :: FiberTensorFType(ElementLevelFType(fv=False)), ##changed#17442_local#18282 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: #D_prev#17452, #changed#17442, D, D_new, G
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
    Finch.@finch_kernel function kernel_a6d70a80fca243959860791f57e5bee0(v0,v1,v2,v3,v4,v5,v6,v7,v8)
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
    local D, _ok_17432, _condition_17433, __ok_17432_local_17494, _delta_17400, _start_17401, __start_17401_local_17511, _init_arg_17403, _init_arg_17404, _D_bucket_17402, _ok_17411, _condition_17431, __delta_17400_local_17546, __ok_17411_local_17549, _bucket_17412, _remaining_17413, _condition_17419, _lo_17414, _hi_17415, _changed_17434, _D_prev_17435, _D_reached_17416, __lo_17414_local_17670, __hi_17415_local_17673, __changed_17434_local_17676, __D_bucket_17402_prev_17446, _active_17447, __lo_17414_local_17766, __hi_17415_local_17769, __changed_17434_local_17772, __bucket_17412_local_17699, __start_17401_local_17702, __delta_17400_local_17705, __remaining_17413_local_17708, _G_L_17405, _G_H_17408, _bucket_17420, _remaining_17421, _condition_17430, __delta_17400_local_17604, _lo_17422, _hi_17423, _changed_17438, _D_prev_17439, __D_bucket_17402_prev_17448, _D_reached_17424, __lo_17422_local_17856, __hi_17423_local_17859, __changed_17438_local_17862, _active_17449, __lo_17422_local_17979, __hi_17423_local_17982, __changed_17438_local_17985, __D_bucket_17402_prev_17450, _D_reached_heavy_17427, __bucket_17420_local_17908, __start_17401_local_17911, __delta_17400_local_17914, __remaining_17421_local_17917, __lo_17422_local_18077, __hi_17423_local_18080, __changed_17438_local_18083, __lo_17422_local_18210, __hi_17423_local_18213, __changed_17438_local_18216, _active_17451, __bucket_17420_local_18135, __start_17401_local_18138, __delta_17400_local_18141, __remaining_17421_local_18144, _changed_17442, _D_prev_17452, D_new, __changed_17442_local_18246, _active_17453, __changed_17442_local_18282
    glam_args = (G, S, )
    D = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(S, 0), finch_size(S, 1), ))
    _ok_17432 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _condition_17433 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    __ok_17432_local_17494 = Finch.Scalar{true, Bool}(true)
    (_condition_17433, D, G, ) = kernel_c5e238d05e404560947d22deaf717ff0(S, G, D, _ok_17432, _condition_17433, __ok_17432_local_17494, finch_size(S, 0), finch_size(S, 1), finch_size(G, 0), finch_size(G, 1))
    __ok_17432_local_17494 = glam_release!(__ok_17432_local_17494, glam_args)
    _ok_17432 = glam_release!(_ok_17432, glam_args)
    if _condition_17433[]
        _condition_17433 = glam_release!(_condition_17433, glam_args)
        _delta_17400 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _start_17401 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
        __start_17401_local_17511 = Finch.Scalar{Inf, Float64}(Inf)
        (_delta_17400, _start_17401, D, G, ) = kernel_6d17fb79ac8b44d3a09f4e6462d6dd0f(D, G, _delta_17400, _start_17401, __start_17401_local_17511, finch_size(D, 0), finch_size(D, 1))
        __start_17401_local_17511 = glam_release!(__start_17401_local_17511, glam_args)
        _init_arg_17403 = glam_size(D, 0)
        _init_arg_17404 = glam_size(D, 1)
        _D_bucket_17402 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_17403[]) * Int(_init_arg_17404[]))), Int(_init_arg_17404[])), Int(_init_arg_17403[])))
        _init_arg_17403 = glam_release!(_init_arg_17403, glam_args)
        _init_arg_17404 = glam_release!(_init_arg_17404, glam_args)
        _ok_17411 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _condition_17431 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        __delta_17400_local_17546 = Finch.Scalar{0.0, Float64}(0.0)
        __ok_17411_local_17549 = Finch.Scalar{true, Bool}(true)
        (_D_bucket_17402, _condition_17431, _delta_17400, _start_17401, D, G, ) = kernel_43649c18f18045358ba117bb370ef02c(G, _delta_17400, _D_bucket_17402, _start_17401, D, _ok_17411, _condition_17431, __delta_17400_local_17546, __ok_17411_local_17549, finch_size(G, 0), finch_size(G, 1))
        __delta_17400_local_17546 = glam_release!(__delta_17400_local_17546, glam_args)
        __ok_17411_local_17549 = glam_release!(__ok_17411_local_17549, glam_args)
        _ok_17411 = glam_release!(_ok_17411, glam_args)
        if _condition_17431[]
            _condition_17431 = glam_release!(_condition_17431, glam_args)
            _bucket_17412 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _remaining_17413 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _condition_17419 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_bucket_17412, _condition_17419, _delta_17400, _start_17401, D, G, ) = kernel_971f9d43cb1849b7a38a9538dd80417c(_delta_17400, _start_17401, D, G, _bucket_17412, _remaining_17413, _condition_17419)
            _D_bucket_17402 = glam_release!(_D_bucket_17402, glam_args)
            _remaining_17413 = glam_release!(_remaining_17413, glam_args)
            while _condition_17419[]
                _condition_17419 = glam_release!(_condition_17419, glam_args)
                _lo_17414 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_17415 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _changed_17434 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_bucket_17412, _changed_17434, _delta_17400, _hi_17415, _lo_17414, _start_17401, D, G, ) = kernel_a218e4e6cbe44191838bbd54b3c30e05(_start_17401, _bucket_17412, _delta_17400, D, G, _lo_17414, _hi_17415, _changed_17434)
                while _changed_17434[]
                    _changed_17434 = glam_release!(_changed_17434, glam_args)
                    _D_prev_17435 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                    _D_bucket_17402 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                    _D_reached_17416 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), finch_size(D, 1), ))
                    _changed_17434 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __lo_17414_local_17670 = Finch.Scalar{0.0, Float64}(0.0)
                    __hi_17415_local_17673 = Finch.Scalar{0.0, Float64}(0.0)
                    __changed_17434_local_17676 = Finch.Scalar{false, Bool}(false)
                    (__D_bucket_17402_prev_17446, _bucket_17412, _changed_17434, _delta_17400, _hi_17415, _lo_17414, _start_17401, D, G, ) = kernel_b2f4fd84cd1943f48d31e9c7cac11097(D, _lo_17414, _hi_17415, G, _bucket_17412, _delta_17400, _start_17401, _D_prev_17435, _D_bucket_17402, _D_reached_17416, _changed_17434, __lo_17414_local_17670, __hi_17415_local_17673, __changed_17434_local_17676, finch_size(D, 0), finch_size(D, 1))
                    __changed_17434_local_17676 = glam_release!(__changed_17434_local_17676, glam_args)
                    __hi_17415_local_17673 = glam_release!(__hi_17415_local_17673, glam_args)
                    __lo_17414_local_17670 = glam_release!(__lo_17414_local_17670, glam_args)
                    _D_prev_17435 = glam_release!(_D_prev_17435, glam_args)
                    _D_reached_17416 = glam_release!(_D_reached_17416, glam_args)
                    while _changed_17434[]
                        _changed_17434 = glam_release!(_changed_17434, glam_args)
                        _D_prev_17435 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                        _D_bucket_17402 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                        _active_17447 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(D, 0), finch_size(D, 1), ))
                        _D_reached_17416 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), finch_size(D, 1), ))
                        _changed_17434 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __lo_17414_local_17766 = Finch.Scalar{0.0, Float64}(0.0)
                        __hi_17415_local_17769 = Finch.Scalar{0.0, Float64}(0.0)
                        __changed_17434_local_17772 = Finch.Scalar{false, Bool}(false)
                        (__D_bucket_17402_prev_17446, _bucket_17412, _changed_17434, _delta_17400, _hi_17415, _lo_17414, _start_17401, D, G, ) = kernel_8a026da659084f3ca3ea98bde90ebadb(D, _lo_17414, _hi_17415, __D_bucket_17402_prev_17446, G, _bucket_17412, _delta_17400, _start_17401, _D_prev_17435, _D_bucket_17402, _active_17447, _D_reached_17416, _changed_17434, __lo_17414_local_17766, __hi_17415_local_17769, __changed_17434_local_17772, finch_size(D, 0), finch_size(D, 1))
                        __changed_17434_local_17772 = glam_release!(__changed_17434_local_17772, glam_args)
                        __hi_17415_local_17769 = glam_release!(__hi_17415_local_17769, glam_args)
                        __lo_17414_local_17766 = glam_release!(__lo_17414_local_17766, glam_args)
                        _D_bucket_17402 = glam_release!(_D_bucket_17402, glam_args)
                        _D_prev_17435 = glam_release!(_D_prev_17435, glam_args)
                        _D_reached_17416 = glam_release!(_D_reached_17416, glam_args)
                        _active_17447 = glam_release!(_active_17447, glam_args)
                    end
                    _changed_17434 = glam_release!(_changed_17434, glam_args)
                    break
                end
                _changed_17434 = glam_release!(_changed_17434, glam_args)
                _remaining_17413 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _condition_17419 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __bucket_17412_local_17699 = Finch.Scalar{0, Int64}(0)
                __start_17401_local_17702 = Finch.Scalar{Inf, Float64}(Inf)
                __delta_17400_local_17705 = Finch.Scalar{0.0, Float64}(0.0)
                __remaining_17413_local_17708 = Finch.Scalar{0, Int64}(0)
                (_bucket_17412, _condition_17419, _delta_17400, _start_17401, D, G, ) = kernel_bb63456247c84948bda3f25b66ce249b(_bucket_17412, D, _start_17401, _delta_17400, G, _remaining_17413, _condition_17419, __bucket_17412_local_17699, __start_17401_local_17702, __delta_17400_local_17705, __remaining_17413_local_17708, finch_size(D, 0), finch_size(D, 1))
                __bucket_17412_local_17699 = glam_release!(__bucket_17412_local_17699, glam_args)
                __delta_17400_local_17705 = glam_release!(__delta_17400_local_17705, glam_args)
                __remaining_17413_local_17708 = glam_release!(__remaining_17413_local_17708, glam_args)
                __start_17401_local_17702 = glam_release!(__start_17401_local_17702, glam_args)
                _hi_17415 = glam_release!(_hi_17415, glam_args)
                _lo_17414 = glam_release!(_lo_17414, glam_args)
                _remaining_17413 = glam_release!(_remaining_17413, glam_args)
            end
            _condition_17419 = glam_release!(_condition_17419, glam_args)
            _bucket_17412 = glam_release!(_bucket_17412, glam_args)
            _delta_17400 = glam_release!(_delta_17400, glam_args)
            _start_17401 = glam_release!(_start_17401, glam_args)
        else
            _condition_17431 = glam_release!(_condition_17431, glam_args)
            _G_L_17405 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(G, 0), finch_size(G, 1), ))
            _G_H_17408 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(G, 0), finch_size(G, 1), ))
            _bucket_17420 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _remaining_17421 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _condition_17430 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            __delta_17400_local_17604 = Finch.Scalar{0.0, Float64}(0.0)
            (_D_bucket_17402, _G_H_17408, _G_L_17405, _bucket_17420, _condition_17430, _delta_17400, _start_17401, D, ) = kernel_da3b4c5c23394a6da3290fe05f5386b8(_delta_17400, G, _D_bucket_17402, _start_17401, D, _G_L_17405, _G_H_17408, _bucket_17420, _remaining_17421, _condition_17430, __delta_17400_local_17604, finch_size(G, 0), finch_size(G, 1))
            __delta_17400_local_17604 = glam_release!(__delta_17400_local_17604, glam_args)
            _remaining_17421 = glam_release!(_remaining_17421, glam_args)
            while _condition_17430[]
                _condition_17430 = glam_release!(_condition_17430, glam_args)
                _lo_17422 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_17423 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _changed_17438 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_D_bucket_17402, _G_H_17408, _G_L_17405, _bucket_17420, _changed_17438, _delta_17400, _hi_17423, _lo_17422, _start_17401, D, ) = kernel_974967e0bc9f4191b3969617b0bc5ac4(_start_17401, _bucket_17420, _delta_17400, _D_bucket_17402, _G_H_17408, _G_L_17405, D, _lo_17422, _hi_17423, _changed_17438)
                while _changed_17438[]
                    _changed_17438 = glam_release!(_changed_17438, glam_args)
                    _D_bucket_17402 = glam_release!(_D_bucket_17402, glam_args)
                    _D_prev_17439 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                    _D_bucket_17402 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                    __D_bucket_17402_prev_17448 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                    _D_reached_17424 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), finch_size(D, 1), ))
                    _changed_17438 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __lo_17422_local_17856 = Finch.Scalar{0.0, Float64}(0.0)
                    __hi_17423_local_17859 = Finch.Scalar{0.0, Float64}(0.0)
                    __changed_17438_local_17862 = Finch.Scalar{false, Bool}(false)
                    (__D_bucket_17402_prev_17448, _D_bucket_17402, _G_H_17408, _G_L_17405, _bucket_17420, _changed_17438, _delta_17400, _hi_17423, _lo_17422, _start_17401, D, ) = kernel_ed4d6f3622134c9bab98d23b4fd89617(D, _lo_17422, _hi_17423, _G_L_17405, _G_H_17408, _bucket_17420, _delta_17400, _start_17401, _D_prev_17439, _D_bucket_17402, __D_bucket_17402_prev_17448, _D_reached_17424, _changed_17438, __lo_17422_local_17856, __hi_17423_local_17859, __changed_17438_local_17862, finch_size(D, 0), finch_size(D, 1))
                    __changed_17438_local_17862 = glam_release!(__changed_17438_local_17862, glam_args)
                    __hi_17423_local_17859 = glam_release!(__hi_17423_local_17859, glam_args)
                    __lo_17422_local_17856 = glam_release!(__lo_17422_local_17856, glam_args)
                    _D_prev_17439 = glam_release!(_D_prev_17439, glam_args)
                    _D_reached_17424 = glam_release!(_D_reached_17424, glam_args)
                    while _changed_17438[]
                        _changed_17438 = glam_release!(_changed_17438, glam_args)
                        _D_bucket_17402 = glam_release!(_D_bucket_17402, glam_args)
                        _D_prev_17439 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                        _D_bucket_17402 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                        _active_17449 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(D, 0), finch_size(D, 1), ))
                        _D_reached_17424 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), finch_size(D, 1), ))
                        _changed_17438 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __lo_17422_local_17979 = Finch.Scalar{0.0, Float64}(0.0)
                        __hi_17423_local_17982 = Finch.Scalar{0.0, Float64}(0.0)
                        __changed_17438_local_17985 = Finch.Scalar{false, Bool}(false)
                        (__D_bucket_17402_prev_17448, _D_bucket_17402, _G_H_17408, _G_L_17405, _bucket_17420, _changed_17438, _delta_17400, _hi_17423, _lo_17422, _start_17401, D, ) = kernel_762a858fa35c4d8ab306c57fac2f8450(D, _lo_17422, _hi_17423, __D_bucket_17402_prev_17448, _G_L_17405, _G_H_17408, _bucket_17420, _delta_17400, _start_17401, _D_prev_17439, _D_bucket_17402, _active_17449, _D_reached_17424, _changed_17438, __lo_17422_local_17979, __hi_17423_local_17982, __changed_17438_local_17985, finch_size(D, 0), finch_size(D, 1))
                        __changed_17438_local_17985 = glam_release!(__changed_17438_local_17985, glam_args)
                        __hi_17423_local_17982 = glam_release!(__hi_17423_local_17982, glam_args)
                        __lo_17422_local_17979 = glam_release!(__lo_17422_local_17979, glam_args)
                        _D_prev_17439 = glam_release!(_D_prev_17439, glam_args)
                        _D_reached_17424 = glam_release!(_D_reached_17424, glam_args)
                        _active_17449 = glam_release!(_active_17449, glam_args)
                    end
                    _changed_17438 = glam_release!(_changed_17438, glam_args)
                    break
                end
                _changed_17438 = glam_release!(_changed_17438, glam_args)
                __D_bucket_17402_prev_17450 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_17402, 0), finch_size(_D_bucket_17402, 1), ))
                _D_reached_heavy_17427 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_17402, 0), finch_size(_G_H_17408, 1), ))
                _remaining_17421 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _condition_17430 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __bucket_17420_local_17908 = Finch.Scalar{0, Int64}(0)
                __start_17401_local_17911 = Finch.Scalar{Inf, Float64}(Inf)
                __delta_17400_local_17914 = Finch.Scalar{0.0, Float64}(0.0)
                __remaining_17421_local_17917 = Finch.Scalar{0, Int64}(0)
                (__D_bucket_17402_prev_17450, _D_bucket_17402, _G_H_17408, _G_L_17405, _bucket_17420, _condition_17430, _delta_17400, _start_17401, D, ) = kernel_65d406b5364a4e30a3df679e9cbadd21(_D_bucket_17402, _G_H_17408, D, _bucket_17420, _start_17401, _delta_17400, _G_L_17405, __D_bucket_17402_prev_17450, _D_reached_heavy_17427, _remaining_17421, _condition_17430, __bucket_17420_local_17908, __start_17401_local_17911, __delta_17400_local_17914, __remaining_17421_local_17917, finch_size(_D_bucket_17402, 0), finch_size(_D_bucket_17402, 1), finch_size(_G_H_17408, 1))
                __bucket_17420_local_17908 = glam_release!(__bucket_17420_local_17908, glam_args)
                __delta_17400_local_17914 = glam_release!(__delta_17400_local_17914, glam_args)
                __remaining_17421_local_17917 = glam_release!(__remaining_17421_local_17917, glam_args)
                __start_17401_local_17911 = glam_release!(__start_17401_local_17911, glam_args)
                _D_reached_heavy_17427 = glam_release!(_D_reached_heavy_17427, glam_args)
                _hi_17423 = glam_release!(_hi_17423, glam_args)
                _lo_17422 = glam_release!(_lo_17422, glam_args)
                _remaining_17421 = glam_release!(_remaining_17421, glam_args)
                while _condition_17430[]
                    _condition_17430 = glam_release!(_condition_17430, glam_args)
                    _lo_17422 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _hi_17423 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _changed_17438 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_bucket_17402_prev_17450, _D_bucket_17402, _G_H_17408, _G_L_17405, _bucket_17420, _changed_17438, _delta_17400, _hi_17423, _lo_17422, _start_17401, D, ) = kernel_1b6f57ad67364578ab631299a3206931(_start_17401, _bucket_17420, _delta_17400, __D_bucket_17402_prev_17450, _D_bucket_17402, _G_H_17408, _G_L_17405, D, _lo_17422, _hi_17423, _changed_17438)
                    while _changed_17438[]
                        _changed_17438 = glam_release!(_changed_17438, glam_args)
                        _D_bucket_17402 = glam_release!(_D_bucket_17402, glam_args)
                        _D_prev_17439 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                        _D_bucket_17402 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                        __D_bucket_17402_prev_17448 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                        _D_reached_17424 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), finch_size(D, 1), ))
                        _changed_17438 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __lo_17422_local_18077 = Finch.Scalar{0.0, Float64}(0.0)
                        __hi_17423_local_18080 = Finch.Scalar{0.0, Float64}(0.0)
                        __changed_17438_local_18083 = Finch.Scalar{false, Bool}(false)
                        (__D_bucket_17402_prev_17448, __D_bucket_17402_prev_17450, _D_bucket_17402, _G_H_17408, _G_L_17405, _bucket_17420, _changed_17438, _delta_17400, _hi_17423, _lo_17422, _start_17401, D, ) = kernel_d785c138ffd0442c817f34b297bef099(D, _lo_17422, _hi_17423, _G_L_17405, __D_bucket_17402_prev_17450, _G_H_17408, _bucket_17420, _delta_17400, _start_17401, _D_prev_17439, _D_bucket_17402, __D_bucket_17402_prev_17448, _D_reached_17424, _changed_17438, __lo_17422_local_18077, __hi_17423_local_18080, __changed_17438_local_18083, finch_size(D, 0), finch_size(D, 1))
                        __changed_17438_local_18083 = glam_release!(__changed_17438_local_18083, glam_args)
                        __hi_17423_local_18080 = glam_release!(__hi_17423_local_18080, glam_args)
                        __lo_17422_local_18077 = glam_release!(__lo_17422_local_18077, glam_args)
                        _D_prev_17439 = glam_release!(_D_prev_17439, glam_args)
                        _D_reached_17424 = glam_release!(_D_reached_17424, glam_args)
                        while _changed_17438[]
                            _changed_17438 = glam_release!(_changed_17438, glam_args)
                            _D_bucket_17402 = glam_release!(_D_bucket_17402, glam_args)
                            _D_prev_17439 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                            _D_bucket_17402 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                            _active_17449 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(D, 0), finch_size(D, 1), ))
                            _D_reached_17424 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), finch_size(D, 1), ))
                            _changed_17438 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            __lo_17422_local_18210 = Finch.Scalar{0.0, Float64}(0.0)
                            __hi_17423_local_18213 = Finch.Scalar{0.0, Float64}(0.0)
                            __changed_17438_local_18216 = Finch.Scalar{false, Bool}(false)
                            (__D_bucket_17402_prev_17448, __D_bucket_17402_prev_17450, _D_bucket_17402, _G_H_17408, _G_L_17405, _bucket_17420, _changed_17438, _delta_17400, _hi_17423, _lo_17422, _start_17401, D, ) = kernel_2b39007287b84542a40fcf7a92a163b8(D, _lo_17422, _hi_17423, __D_bucket_17402_prev_17448, _G_L_17405, __D_bucket_17402_prev_17450, _G_H_17408, _bucket_17420, _delta_17400, _start_17401, _D_prev_17439, _D_bucket_17402, _active_17449, _D_reached_17424, _changed_17438, __lo_17422_local_18210, __hi_17423_local_18213, __changed_17438_local_18216, finch_size(D, 0), finch_size(D, 1))
                            __changed_17438_local_18216 = glam_release!(__changed_17438_local_18216, glam_args)
                            __hi_17423_local_18213 = glam_release!(__hi_17423_local_18213, glam_args)
                            __lo_17422_local_18210 = glam_release!(__lo_17422_local_18210, glam_args)
                            _D_prev_17439 = glam_release!(_D_prev_17439, glam_args)
                            _D_reached_17424 = glam_release!(_D_reached_17424, glam_args)
                            _active_17449 = glam_release!(_active_17449, glam_args)
                        end
                        _changed_17438 = glam_release!(_changed_17438, glam_args)
                        break
                    end
                    _changed_17438 = glam_release!(_changed_17438, glam_args)
                    _active_17451 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(__D_bucket_17402_prev_17450, 0), finch_size(__D_bucket_17402_prev_17450, 1), ))
                    _D_reached_heavy_17427 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_bucket_17402_prev_17450, 0), finch_size(_G_H_17408, 1), ))
                    _remaining_17421 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _condition_17430 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __bucket_17420_local_18135 = Finch.Scalar{0, Int64}(0)
                    __start_17401_local_18138 = Finch.Scalar{Inf, Float64}(Inf)
                    __delta_17400_local_18141 = Finch.Scalar{0.0, Float64}(0.0)
                    __remaining_17421_local_18144 = Finch.Scalar{0, Int64}(0)
                    (__D_bucket_17402_prev_17450, _D_bucket_17402, _G_H_17408, _G_L_17405, _bucket_17420, _condition_17430, _delta_17400, _start_17401, D, ) = kernel_7d5dcbe8f5bb47d0b97a0330df540f26(__D_bucket_17402_prev_17450, _D_bucket_17402, _G_H_17408, D, _bucket_17420, _start_17401, _delta_17400, _G_L_17405, _active_17451, _D_reached_heavy_17427, _remaining_17421, _condition_17430, __bucket_17420_local_18135, __start_17401_local_18138, __delta_17400_local_18141, __remaining_17421_local_18144, finch_size(__D_bucket_17402_prev_17450, 0), finch_size(__D_bucket_17402_prev_17450, 1), finch_size(_G_H_17408, 1))
                    __bucket_17420_local_18135 = glam_release!(__bucket_17420_local_18135, glam_args)
                    __delta_17400_local_18141 = glam_release!(__delta_17400_local_18141, glam_args)
                    __remaining_17421_local_18144 = glam_release!(__remaining_17421_local_18144, glam_args)
                    __start_17401_local_18138 = glam_release!(__start_17401_local_18138, glam_args)
                    _D_reached_heavy_17427 = glam_release!(_D_reached_heavy_17427, glam_args)
                    _active_17451 = glam_release!(_active_17451, glam_args)
                    _hi_17423 = glam_release!(_hi_17423, glam_args)
                    _lo_17422 = glam_release!(_lo_17422, glam_args)
                    _remaining_17421 = glam_release!(_remaining_17421, glam_args)
                end
                _condition_17430 = glam_release!(_condition_17430, glam_args)
                break
            end
            _condition_17430 = glam_release!(_condition_17430, glam_args)
            _D_bucket_17402 = glam_release!(_D_bucket_17402, glam_args)
            _G_H_17408 = glam_release!(_G_H_17408, glam_args)
            _G_L_17405 = glam_release!(_G_L_17405, glam_args)
            _bucket_17420 = glam_release!(_bucket_17420, glam_args)
            _delta_17400 = glam_release!(_delta_17400, glam_args)
            _start_17401 = glam_release!(_start_17401, glam_args)
        end
    else
        _condition_17433 = glam_release!(_condition_17433, glam_args)
        _changed_17442 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_changed_17442, D, G, ) = kernel_ffebe54004df4b2981bec6216d00b594(D, G, _changed_17442)
        while _changed_17442[]
            _changed_17442 = glam_release!(_changed_17442, glam_args)
            _D_prev_17452 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
            D_new = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), finch_size(D, 1), ))
            _changed_17442 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            __changed_17442_local_18246 = Finch.Scalar{false, Bool}(false)
            (_D_prev_17452, _changed_17442, D, D_new, G, ) = kernel_846501c7b6ad4fd689fbf6e7ba2aba13(D, G, _D_prev_17452, D_new, _changed_17442, __changed_17442_local_18246, finch_size(D, 0), finch_size(D, 1))
            __changed_17442_local_18246 = glam_release!(__changed_17442_local_18246, glam_args)
            while _changed_17442[]
                _changed_17442 = glam_release!(_changed_17442, glam_args)
                _active_17453 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(D_new, 0), finch_size(D_new, 1), ))
                _changed_17442 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __changed_17442_local_18282 = Finch.Scalar{false, Bool}(false)
                (_D_prev_17452, _changed_17442, D, D_new, G, ) = kernel_a6d70a80fca243959860791f57e5bee0(D_new, _D_prev_17452, D, G, _active_17453, _changed_17442, __changed_17442_local_18282, finch_size(D_new, 0), finch_size(D_new, 1))
                __changed_17442_local_18282 = glam_release!(__changed_17442_local_18282, glam_args)
                _active_17453 = glam_release!(_active_17453, glam_args)
            end
            _changed_17442 = glam_release!(_changed_17442, glam_args)
            break
        end
        _changed_17442 = glam_release!(_changed_17442, glam_args)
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
