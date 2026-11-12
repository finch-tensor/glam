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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #ok#16973 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#16974 :: FiberTensorFType(ElementLevelFType(fv=False)), ##ok#16973_local#17007 :: LocalScalarFType(_fill_value=StaticFill(np.True_), _element_type=finch.bool)
# produces: #condition#16974, D, G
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
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#16941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16942 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##start#16942_local#17024 :: LocalScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: #delta#16941, #start#16942, D, G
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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#16941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#16943 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #start#16942 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #ok#16952 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#16972 :: FiberTensorFType(ElementLevelFType(fv=False)), ##delta#16941_local#17059 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##ok#16952_local#17062 :: LocalScalarFType(_fill_value=StaticFill(np.True_), _element_type=finch.bool)
# produces: #D_bucket#16943, #condition#16972, #delta#16941, #start#16942, D, G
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
# arguments: #delta#16941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16942 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16953 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#16954 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16960 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #bucket#16953, #condition#16960, #delta#16941, #start#16942, D, G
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
# arguments: #start#16942 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#16953 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#16955 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #changed#16975 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #bucket#16953, #changed#16975, #delta#16941, #hi#16956, #lo#16955, #start#16942, D, G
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
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#16955 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16953 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16942 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_prev#16976 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#16943 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#16957 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #changed#16975 :: FiberTensorFType(ElementLevelFType(fv=False)), ##lo#16955_local#17183 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#16956_local#17186 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##changed#16975_local#17189 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: #bucket#16953, #changed#16975, #delta#16941, #hi#16956, #lo#16955, #start#16942, D, G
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
    Finch.@finch_kernel function kernel_6fb99f81ae494b22abc87db89641aa98(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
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
# arguments: #bucket#16953 :: FiberTensorFType(ElementLevelFType(fv=0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #start#16942 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#16941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #remaining#16954 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16960 :: FiberTensorFType(ElementLevelFType(fv=False)), ##bucket#16953_local#17212 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64), ##start#16942_local#17215 :: LocalScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64), ##delta#16941_local#17218 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##remaining#16954_local#17221 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: #bucket#16953, #condition#16960, #delta#16941, #start#16942, D, G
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

# block kernel 7
# arguments: #delta#16941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#16943 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #start#16942 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#16946 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#16949 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16961 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#16962 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16971 :: FiberTensorFType(ElementLevelFType(fv=False)), ##delta#16941_local#17117 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: #D_bucket#16943, #G_H#16949, #G_L#16946, #bucket#16961, #condition#16971, #delta#16941, #start#16942, D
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

# block kernel 8
# arguments: #start#16942 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#16961 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#16943 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#16949 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16946 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#16963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16964 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #changed#16979 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#16943, #G_H#16949, #G_L#16946, #bucket#16961, #changed#16979, #delta#16941, #hi#16964, #lo#16963, #start#16942, D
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

# block kernel 9
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#16963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16964 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#16946 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#16949 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16961 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16942 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_prev#16980 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#16943 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#16965 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #changed#16979 :: FiberTensorFType(ElementLevelFType(fv=False)), ##lo#16963_local#17299 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#16964_local#17302 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##changed#16979_local#17305 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: #D_bucket#16943, #G_H#16949, #G_L#16946, #bucket#16961, #changed#16979, #delta#16941, #hi#16964, #lo#16963, #start#16942, D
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
    Finch.@finch_kernel function kernel_5280fe415e3349c19151b97832f3b08f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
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
# arguments: #D_bucket#16943 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#16949 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#16961 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#16942 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#16941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#16946 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#16968 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #remaining#16962 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16971 :: FiberTensorFType(ElementLevelFType(fv=False)), ##bucket#16961_local#17345 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64), ##start#16942_local#17348 :: LocalScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64), ##delta#16941_local#17351 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##remaining#16962_local#17354 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: #D_bucket#16943, #G_H#16949, #G_L#16946, #bucket#16961, #condition#16971, #delta#16941, #start#16942, D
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
    Finch.@finch_kernel function kernel_14e851b3aea54fc092ad50f007ce9a79(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#16983 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #changed#16983, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_ffebe54004df4b2981bec6216d00b594(v0,v1,v2)
        v2[] := true
        return v2,v0,v1
    end
end)

# block kernel 12
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#16984 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #changed#16983 :: FiberTensorFType(ElementLevelFType(fv=False)), ##changed#16983_local#17384 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: #changed#16983, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = 1
        v7 = 1
    Finch.@finch_kernel function kernel_37990a55f35246469a94bcc84a9409c2(v0,v1,v2,v3,v4,v5,v6,v7)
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
    local D, _ok_16973, _condition_16974, __ok_16973_local_17007, _delta_16941, _start_16942, __start_16942_local_17024, _init_arg_16944, _init_arg_16945, _D_bucket_16943, _ok_16952, _condition_16972, __delta_16941_local_17059, __ok_16952_local_17062, _bucket_16953, _remaining_16954, _condition_16960, _lo_16955, _hi_16956, _changed_16975, _D_prev_16976, _D_reached_16957, __lo_16955_local_17183, __hi_16956_local_17186, __changed_16975_local_17189, __bucket_16953_local_17212, __start_16942_local_17215, __delta_16941_local_17218, __remaining_16954_local_17221, _G_L_16946, _G_H_16949, _bucket_16961, _remaining_16962, _condition_16971, __delta_16941_local_17117, _lo_16963, _hi_16964, _changed_16979, _D_prev_16980, _D_reached_16965, __lo_16963_local_17299, __hi_16964_local_17302, __changed_16979_local_17305, _D_reached_heavy_16968, __bucket_16961_local_17345, __start_16942_local_17348, __delta_16941_local_17351, __remaining_16962_local_17354, _changed_16983, _D_prev_16984, D_new, __changed_16983_local_17384
    glam_args = (G, S, )
    D = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(S, 0), finch_size(S, 1), ))
    _ok_16973 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _condition_16974 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    __ok_16973_local_17007 = Finch.Scalar{true, Bool}(true)
    (_condition_16974, D, G, ) = kernel_c5e238d05e404560947d22deaf717ff0(S, G, D, _ok_16973, _condition_16974, __ok_16973_local_17007, finch_size(S, 0), finch_size(S, 1), finch_size(G, 0), finch_size(G, 1))
    __ok_16973_local_17007 = glam_release!(__ok_16973_local_17007, glam_args)
    _ok_16973 = glam_release!(_ok_16973, glam_args)
    if _condition_16974[]
        _condition_16974 = glam_release!(_condition_16974, glam_args)
        _delta_16941 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _start_16942 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
        __start_16942_local_17024 = Finch.Scalar{Inf, Float64}(Inf)
        (_delta_16941, _start_16942, D, G, ) = kernel_6d17fb79ac8b44d3a09f4e6462d6dd0f(D, G, _delta_16941, _start_16942, __start_16942_local_17024, finch_size(D, 0), finch_size(D, 1))
        __start_16942_local_17024 = glam_release!(__start_16942_local_17024, glam_args)
        _init_arg_16944 = glam_size(D, 0)
        _init_arg_16945 = glam_size(D, 1)
        _D_bucket_16943 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_16944[]) * Int(_init_arg_16945[]))), Int(_init_arg_16945[])), Int(_init_arg_16944[])))
        _init_arg_16944 = glam_release!(_init_arg_16944, glam_args)
        _init_arg_16945 = glam_release!(_init_arg_16945, glam_args)
        _ok_16952 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _condition_16972 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        __delta_16941_local_17059 = Finch.Scalar{0.0, Float64}(0.0)
        __ok_16952_local_17062 = Finch.Scalar{true, Bool}(true)
        (_D_bucket_16943, _condition_16972, _delta_16941, _start_16942, D, G, ) = kernel_43649c18f18045358ba117bb370ef02c(G, _delta_16941, _D_bucket_16943, _start_16942, D, _ok_16952, _condition_16972, __delta_16941_local_17059, __ok_16952_local_17062, finch_size(G, 0), finch_size(G, 1))
        __delta_16941_local_17059 = glam_release!(__delta_16941_local_17059, glam_args)
        __ok_16952_local_17062 = glam_release!(__ok_16952_local_17062, glam_args)
        _ok_16952 = glam_release!(_ok_16952, glam_args)
        if _condition_16972[]
            _condition_16972 = glam_release!(_condition_16972, glam_args)
            _bucket_16953 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _remaining_16954 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _condition_16960 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_bucket_16953, _condition_16960, _delta_16941, _start_16942, D, G, ) = kernel_971f9d43cb1849b7a38a9538dd80417c(_delta_16941, _start_16942, D, G, _bucket_16953, _remaining_16954, _condition_16960)
            _D_bucket_16943 = glam_release!(_D_bucket_16943, glam_args)
            _remaining_16954 = glam_release!(_remaining_16954, glam_args)
            while _condition_16960[]
                _condition_16960 = glam_release!(_condition_16960, glam_args)
                _lo_16955 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_16956 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _changed_16975 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_bucket_16953, _changed_16975, _delta_16941, _hi_16956, _lo_16955, _start_16942, D, G, ) = kernel_a218e4e6cbe44191838bbd54b3c30e05(_start_16942, _bucket_16953, _delta_16941, D, G, _lo_16955, _hi_16956, _changed_16975)
                while _changed_16975[]
                    _changed_16975 = glam_release!(_changed_16975, glam_args)
                    _D_prev_16976 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                    _D_bucket_16943 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                    _D_reached_16957 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), finch_size(D, 1), ))
                    _changed_16975 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __lo_16955_local_17183 = Finch.Scalar{0.0, Float64}(0.0)
                    __hi_16956_local_17186 = Finch.Scalar{0.0, Float64}(0.0)
                    __changed_16975_local_17189 = Finch.Scalar{false, Bool}(false)
                    (_bucket_16953, _changed_16975, _delta_16941, _hi_16956, _lo_16955, _start_16942, D, G, ) = kernel_6fb99f81ae494b22abc87db89641aa98(D, _lo_16955, _hi_16956, G, _bucket_16953, _delta_16941, _start_16942, _D_prev_16976, _D_bucket_16943, _D_reached_16957, _changed_16975, __lo_16955_local_17183, __hi_16956_local_17186, __changed_16975_local_17189, finch_size(D, 0), finch_size(D, 1))
                    __changed_16975_local_17189 = glam_release!(__changed_16975_local_17189, glam_args)
                    __hi_16956_local_17186 = glam_release!(__hi_16956_local_17186, glam_args)
                    __lo_16955_local_17183 = glam_release!(__lo_16955_local_17183, glam_args)
                    _D_bucket_16943 = glam_release!(_D_bucket_16943, glam_args)
                    _D_prev_16976 = glam_release!(_D_prev_16976, glam_args)
                    _D_reached_16957 = glam_release!(_D_reached_16957, glam_args)
                end
                _changed_16975 = glam_release!(_changed_16975, glam_args)
                _remaining_16954 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _condition_16960 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __bucket_16953_local_17212 = Finch.Scalar{0, Int64}(0)
                __start_16942_local_17215 = Finch.Scalar{Inf, Float64}(Inf)
                __delta_16941_local_17218 = Finch.Scalar{0.0, Float64}(0.0)
                __remaining_16954_local_17221 = Finch.Scalar{0, Int64}(0)
                (_bucket_16953, _condition_16960, _delta_16941, _start_16942, D, G, ) = kernel_bb63456247c84948bda3f25b66ce249b(_bucket_16953, D, _start_16942, _delta_16941, G, _remaining_16954, _condition_16960, __bucket_16953_local_17212, __start_16942_local_17215, __delta_16941_local_17218, __remaining_16954_local_17221, finch_size(D, 0), finch_size(D, 1))
                __bucket_16953_local_17212 = glam_release!(__bucket_16953_local_17212, glam_args)
                __delta_16941_local_17218 = glam_release!(__delta_16941_local_17218, glam_args)
                __remaining_16954_local_17221 = glam_release!(__remaining_16954_local_17221, glam_args)
                __start_16942_local_17215 = glam_release!(__start_16942_local_17215, glam_args)
                _hi_16956 = glam_release!(_hi_16956, glam_args)
                _lo_16955 = glam_release!(_lo_16955, glam_args)
                _remaining_16954 = glam_release!(_remaining_16954, glam_args)
            end
            _condition_16960 = glam_release!(_condition_16960, glam_args)
            _bucket_16953 = glam_release!(_bucket_16953, glam_args)
            _delta_16941 = glam_release!(_delta_16941, glam_args)
            _start_16942 = glam_release!(_start_16942, glam_args)
        else
            _condition_16972 = glam_release!(_condition_16972, glam_args)
            _G_L_16946 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            _G_H_16949 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            _bucket_16961 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _remaining_16962 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _condition_16971 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            __delta_16941_local_17117 = Finch.Scalar{0.0, Float64}(0.0)
            (_D_bucket_16943, _G_H_16949, _G_L_16946, _bucket_16961, _condition_16971, _delta_16941, _start_16942, D, ) = kernel_da3b4c5c23394a6da3290fe05f5386b8(_delta_16941, G, _D_bucket_16943, _start_16942, D, _G_L_16946, _G_H_16949, _bucket_16961, _remaining_16962, _condition_16971, __delta_16941_local_17117, finch_size(G, 0), finch_size(G, 1))
            __delta_16941_local_17117 = glam_release!(__delta_16941_local_17117, glam_args)
            _remaining_16962 = glam_release!(_remaining_16962, glam_args)
            while _condition_16971[]
                _condition_16971 = glam_release!(_condition_16971, glam_args)
                _lo_16963 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_16964 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _changed_16979 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_D_bucket_16943, _G_H_16949, _G_L_16946, _bucket_16961, _changed_16979, _delta_16941, _hi_16964, _lo_16963, _start_16942, D, ) = kernel_974967e0bc9f4191b3969617b0bc5ac4(_start_16942, _bucket_16961, _delta_16941, _D_bucket_16943, _G_H_16949, _G_L_16946, D, _lo_16963, _hi_16964, _changed_16979)
                while _changed_16979[]
                    _changed_16979 = glam_release!(_changed_16979, glam_args)
                    _D_bucket_16943 = glam_release!(_D_bucket_16943, glam_args)
                    _D_prev_16980 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                    _D_bucket_16943 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                    _D_reached_16965 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), finch_size(D, 1), ))
                    _changed_16979 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __lo_16963_local_17299 = Finch.Scalar{0.0, Float64}(0.0)
                    __hi_16964_local_17302 = Finch.Scalar{0.0, Float64}(0.0)
                    __changed_16979_local_17305 = Finch.Scalar{false, Bool}(false)
                    (_D_bucket_16943, _G_H_16949, _G_L_16946, _bucket_16961, _changed_16979, _delta_16941, _hi_16964, _lo_16963, _start_16942, D, ) = kernel_5280fe415e3349c19151b97832f3b08f(D, _lo_16963, _hi_16964, _G_L_16946, _G_H_16949, _bucket_16961, _delta_16941, _start_16942, _D_prev_16980, _D_bucket_16943, _D_reached_16965, _changed_16979, __lo_16963_local_17299, __hi_16964_local_17302, __changed_16979_local_17305, finch_size(D, 0), finch_size(D, 1))
                    __changed_16979_local_17305 = glam_release!(__changed_16979_local_17305, glam_args)
                    __hi_16964_local_17302 = glam_release!(__hi_16964_local_17302, glam_args)
                    __lo_16963_local_17299 = glam_release!(__lo_16963_local_17299, glam_args)
                    _D_prev_16980 = glam_release!(_D_prev_16980, glam_args)
                    _D_reached_16965 = glam_release!(_D_reached_16965, glam_args)
                end
                _changed_16979 = glam_release!(_changed_16979, glam_args)
                _D_reached_heavy_16968 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_16943, 0), finch_size(_G_H_16949, 1), ))
                _remaining_16962 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _condition_16971 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __bucket_16961_local_17345 = Finch.Scalar{0, Int64}(0)
                __start_16942_local_17348 = Finch.Scalar{Inf, Float64}(Inf)
                __delta_16941_local_17351 = Finch.Scalar{0.0, Float64}(0.0)
                __remaining_16962_local_17354 = Finch.Scalar{0, Int64}(0)
                (_D_bucket_16943, _G_H_16949, _G_L_16946, _bucket_16961, _condition_16971, _delta_16941, _start_16942, D, ) = kernel_14e851b3aea54fc092ad50f007ce9a79(_D_bucket_16943, _G_H_16949, D, _bucket_16961, _start_16942, _delta_16941, _G_L_16946, _D_reached_heavy_16968, _remaining_16962, _condition_16971, __bucket_16961_local_17345, __start_16942_local_17348, __delta_16941_local_17351, __remaining_16962_local_17354, finch_size(_D_bucket_16943, 0), finch_size(_D_bucket_16943, 1), finch_size(_G_H_16949, 1))
                __bucket_16961_local_17345 = glam_release!(__bucket_16961_local_17345, glam_args)
                __delta_16941_local_17351 = glam_release!(__delta_16941_local_17351, glam_args)
                __remaining_16962_local_17354 = glam_release!(__remaining_16962_local_17354, glam_args)
                __start_16942_local_17348 = glam_release!(__start_16942_local_17348, glam_args)
                _D_reached_heavy_16968 = glam_release!(_D_reached_heavy_16968, glam_args)
                _hi_16964 = glam_release!(_hi_16964, glam_args)
                _lo_16963 = glam_release!(_lo_16963, glam_args)
                _remaining_16962 = glam_release!(_remaining_16962, glam_args)
            end
            _condition_16971 = glam_release!(_condition_16971, glam_args)
            _D_bucket_16943 = glam_release!(_D_bucket_16943, glam_args)
            _G_H_16949 = glam_release!(_G_H_16949, glam_args)
            _G_L_16946 = glam_release!(_G_L_16946, glam_args)
            _bucket_16961 = glam_release!(_bucket_16961, glam_args)
            _delta_16941 = glam_release!(_delta_16941, glam_args)
            _start_16942 = glam_release!(_start_16942, glam_args)
        end
    else
        _condition_16974 = glam_release!(_condition_16974, glam_args)
        _changed_16983 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_changed_16983, D, G, ) = kernel_ffebe54004df4b2981bec6216d00b594(D, G, _changed_16983)
        while _changed_16983[]
            _changed_16983 = glam_release!(_changed_16983, glam_args)
            _D_prev_16984 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
            D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
            _changed_16983 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            __changed_16983_local_17384 = Finch.Scalar{false, Bool}(false)
            (_changed_16983, D, G, ) = kernel_37990a55f35246469a94bcc84a9409c2(D, G, _D_prev_16984, D_new, _changed_16983, __changed_16983_local_17384, finch_size(D, 0), finch_size(D, 1))
            __changed_16983_local_17384 = glam_release!(__changed_16983_local_17384, glam_args)
            _D_prev_16984 = glam_release!(_D_prev_16984, glam_args)
            D_new = glam_release!(D_new, glam_args)
        end
        _changed_16983 = glam_release!(_changed_16983, glam_args)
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
