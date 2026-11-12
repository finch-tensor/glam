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
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), source :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #ok#12761 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#12762 :: FiberTensorFType(ElementLevelFType(fv=False)), ##ok#12761_local#12787 :: LocalScalarFType(_fill_value=StaticFill(np.True_), _element_type=finch.bool)
# produces: #condition#12762, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(true, Bool[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Scalar{true, Bool}(true)
        v7 = 1
        v8 = 1
    Finch.@finch_kernel function kernel_c36cbbee01ef4e2dacb960a83ac66c4d(v0,v1,v2,v3,v4,v5,v7,v8)
        v0 .= Inf
        v0[identity(v1[] + 1)] <<Finch.initwrite(Inf)>>= 0.0
        v5 .= true
        for v9 = 1:v7
            for v10 = 1:v8
                v5[] &= (0 <= v2[v10,v9])
            end
        end
        v4 .= false
        v4[] <<Finch.initwrite(false)>>= v5[]
        return v4,v0,v2
    end
end)

# block kernel 1
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#12733 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#12734 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##start#12734_local#12802 :: LocalScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: #delta#12733, #start#12734, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v4 = Finch.Scalar{Inf, Float64}(Inf)
        v5 = 1
    Finch.@finch_kernel function kernel_063a5c4ac03142719814d208738aca93(v0,v1,v2,v3,v4,v5)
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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#12733 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#12735 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #start#12734 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #ok#12743 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#12760 :: FiberTensorFType(ElementLevelFType(fv=False)), ##delta#12733_local#12834 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##ok#12743_local#12837 :: LocalScalarFType(_fill_value=StaticFill(np.True_), _element_type=finch.bool)
# produces: #D_bucket#12735, #condition#12760, #delta#12733, #start#12734, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(true, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{true, Bool}(true)
        v9 = 1
        v10 = 1
    Finch.@finch_kernel function kernel_099662bd29db4b229d8d94eed26d263c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v7 .= 0.0
        v7[] := v1[]
        v8 .= true
        for v13 = 1:v9
            for v14 = 1:v10
                let v15 = v0[v14,v13]
                    v8[] &= Finch.or(isequal(v15,Inf),!((v7[] <= v15)))
                end
            end
        end
        v6 .= false
        v6[] <<Finch.initwrite(false)>>= v8[]
        return v2,v6,v1,v3,v4,v0
    end
end)

# block kernel 3
# arguments: #delta#12733 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#12734 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#12744 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#12745 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#12750 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #bucket#12744, #condition#12750, #delta#12733, #start#12734, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_050f77d8fc0641c3b3999b4e6a6237a2(v0,v1,v2,v3,v4,v5,v6)
        v4[] := 0
        v5[] := 1
        v6 .= false
        v6[] <<Finch.initwrite(false)>>= (v5[] > 0)
        return v4,v6,v0,v1,v2,v3
    end
end)

# block kernel 4
# arguments: #start#12734 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#12744 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#12733 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#12746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#12747 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #changed#12763 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #bucket#12744, #changed#12763, #delta#12733, #hi#12747, #lo#12746, #start#12734, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_6adf33d59b204293ba87c861cf47e5be(v0,v1,v2,v3,v4,v5,v6,v7)
        v5[] := (v0[] + (v1[] * v2[]))
        v6[] := (v0[] + ((v1[] + 1) * v2[]))
        v7[] := true
        return v1,v7,v2,v6,v5,v0,v3,v4
    end
end)

# block kernel 5
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#12746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#12747 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#12744 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#12733 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#12734 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_prev#12764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#12735 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#12748 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #changed#12763 :: FiberTensorFType(ElementLevelFType(fv=False)), ##lo#12746_local#12945 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#12747_local#12948 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##changed#12763_local#12951 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: #bucket#12744, #changed#12763, #delta#12733, #hi#12747, #lo#12746, #start#12734, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{false, Bool}(false)
        v14 = 1
    Finch.@finch_kernel function kernel_1af4b725858143f5824542f674fafc5e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v11 .= 0.0
        v11[] := v1[]
        v12 .= 0.0
        v12[] := v2[]
        v7 .= Inf
        v8 .= Inf
        for v20 = 1:v14
            let v21 = v0[v20]
                v7[v20] <<Finch.initwrite(Inf)>>= v21
                v8[v20] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v21 >= v11[]),(v21 < v12[])),v21,Inf)
            end
        end
        v9 .= Inf
        for v22 = 1:v14
            let v23 = v8[v22]
                if !isequal(v23,Inf)
                    for v24 = 1:v14
                        let v25 = v3[v24,v22]
                            if !isequal((v23 + v25),Inf)
                                v9[v24] <<min>>= (v23 + v25)
                            end
                        end
                    end
                end
            end
        end
        for v26 = 1:v14
            v0[v26] <<min>>= v9[v26]
        end
        v13 .= false
        for v27 = 1:v14
            v13[] |= !isequal(v0[v27],v7[v27])
        end
        v10 .= false
        v10[] := v13[]
        return v4,v10,v5,v2,v1,v6,v0,v3
    end
end)

# block kernel 6
# arguments: #bucket#12744 :: FiberTensorFType(ElementLevelFType(fv=0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #start#12734 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#12733 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #remaining#12745 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#12750 :: FiberTensorFType(ElementLevelFType(fv=False)), ##bucket#12744_local#12972 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64), ##start#12734_local#12975 :: LocalScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64), ##delta#12733_local#12978 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##remaining#12745_local#12981 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: #bucket#12744, #condition#12750, #delta#12733, #start#12734, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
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
    Finch.@finch_kernel function kernel_a5e774aaf4644ba3aa0cb9f88a05bc7e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v7 .= 0
        v7[] := v0[]
        v8 .= Inf
        v8[] := v2[]
        v9 .= 0.0
        v9[] := v3[]
        v7[] += 1
        v10 .= 0
        for v14 = 1:v11
            let v15 = v1[v14]
                v10[] += Finch.and((v15 >= (v8[] + (v7[] * v9[]))),!isequal(v15,Inf))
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
# arguments: #delta#12733 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#12735 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #start#12734 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#12737 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#12740 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#12751 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#12752 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#12759 :: FiberTensorFType(ElementLevelFType(fv=False)), ##delta#12733_local#12889 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: #D_bucket#12735, #G_H#12740, #G_L#12737, #bucket#12751, #condition#12759, #delta#12733, #start#12734, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_2b2147ceef0045b6b42c16168003e2c9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v10 .= 0.0
        v10[] := v0[]
        v5 .= Inf
        v6 .= Inf
        for v19 = 1:v11
            for v20 = 1:v12
                let v21 = v1[v20,v19]
                    if !isequal(ifelse(!((v10[] <= v21)),v21,Inf),Inf)
                        v5[v20,v19] <<Finch.initwrite(Inf)>>= ifelse(!((v10[] <= v21)),v21,Inf)
                    end
                    if !isequal(ifelse((v10[] <= v21),v21,Inf),Inf)
                        v6[v20,v19] <<Finch.initwrite(Inf)>>= ifelse((v10[] <= v21),v21,Inf)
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
# arguments: #start#12734 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#12751 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#12733 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#12735 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#12740 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#12737 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#12753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#12754 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #changed#12766 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#12735, #G_H#12740, #G_L#12737, #bucket#12751, #changed#12766, #delta#12733, #hi#12754, #lo#12753, #start#12734, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_142a60f79cdb462b8dfc71ea91a34d18(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v7[] := (v0[] + (v1[] * v2[]))
        v8[] := (v0[] + ((v1[] + 1) * v2[]))
        v9[] := true
        return v3,v4,v5,v1,v9,v2,v8,v7,v0,v6
    end
end)

# block kernel 9
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#12753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#12754 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#12737 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#12740 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#12751 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#12733 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#12734 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_prev#12767 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#12735 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#12755 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #changed#12766 :: FiberTensorFType(ElementLevelFType(fv=False)), ##lo#12753_local#13048 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#12754_local#13051 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##changed#12766_local#13054 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: #D_bucket#12735, #G_H#12740, #G_L#12737, #bucket#12751, #changed#12766, #delta#12733, #hi#12754, #lo#12753, #start#12734, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{false, Bool}(false)
        v15 = 1
    Finch.@finch_kernel function kernel_189174a25f15420d902ae411a71fd7bb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v12 .= 0.0
        v12[] := v1[]
        v13 .= 0.0
        v13[] := v2[]
        v8 .= Inf
        v9 .= Inf
        for v23 = 1:v15
            let v24 = v0[v23]
                v8[v23] <<Finch.initwrite(Inf)>>= v24
                v9[v23] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v24 >= v12[]),(v24 < v13[])),v24,Inf)
            end
        end
        v10 .= Inf
        for v25 = 1:v15
            let v26 = v9[v25]
                if !isequal(v26,Inf)
                    for v27 = 1:v15
                        let v28 = v3[v27,v25]
                            if !isequal((v26 + v28),Inf)
                                v10[v27] <<min>>= (v26 + v28)
                            end
                        end
                    end
                end
            end
        end
        for v29 = 1:v15
            v0[v29] <<min>>= v10[v29]
        end
        v14 .= false
        for v30 = 1:v15
            v14[] |= !isequal(v0[v30],v8[v30])
        end
        v11 .= false
        v11[] := v14[]
        return v9,v4,v3,v5,v11,v6,v2,v1,v7,v0
    end
end)

# block kernel 10
# arguments: #D_bucket#12735 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#12740 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#12751 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#12734 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#12733 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#12737 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#12757 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #remaining#12752 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#12759 :: FiberTensorFType(ElementLevelFType(fv=False)), ##bucket#12751_local#13088 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64), ##start#12734_local#13091 :: LocalScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64), ##delta#12733_local#13094 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##remaining#12752_local#13097 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: #D_bucket#12735, #G_H#12740, #G_L#12737, #bucket#12751, #condition#12759, #delta#12733, #start#12734, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Scalar{Inf, Float64}(Inf)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_e9035acc495045b6855d6b149a16d4b8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16)
        v10 .= 0
        v10[] := v3[]
        v11 .= Inf
        v11[] := v4[]
        v12 .= 0.0
        v12[] := v5[]
        v7 .= Inf
        for v21 = 1:v14
            let v22 = v0[v21]
                if !isequal(v22,Inf)
                    for v23 = 1:v16
                        let v24 = v1[v23,v21]
                            if !isequal((v22 + v24),Inf)
                                v7[v23] <<min>>= (v22 + v24)
                            end
                        end
                    end
                end
            end
        end
        for v25 = 1:v16
            v2[v25] <<min>>= v7[v25]
        end
        v10[] += 1
        v13 .= 0
        for v26 = 1:v16
            let v27 = v2[v26]
                v13[] += Finch.and((v27 >= (v11[] + (v10[] * v12[]))),!isequal(v27,Inf))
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
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#12769 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #changed#12769, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_0f5cb431097e462496cb92d3d5a223dc(v0,v1,v2)
        v2[] := true
        return v2,v0,v1
    end
end)

# block kernel 12
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#12770 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #changed#12769 :: FiberTensorFType(ElementLevelFType(fv=False)), ##changed#12769_local#13120 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: #changed#12769, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = 1
    Finch.@finch_kernel function kernel_7fb658430b5146419292f534df0b9e16(v0,v1,v2,v3,v4,v5,v6)
        v2 .= Inf
        v3 .= Inf
        for v11 = 1:v6
            let v12 = v0[v11]
                v2[v11] <<Finch.initwrite(Inf)>>= v12
                if !isequal(v12,Inf)
                    for v13 = 1:v6
                        v3[v13] <<min>>= (v12 + v1[v13,v11])
                    end
                end
            end
        end
        for v14 = 1:v6
            v0[v14] <<min>>= v3[v14]
        end
        v5 .= false
        for v15 = 1:v6
            v5[] |= !isequal(v0[v15],v2[v15])
        end
        v4 .= false
        v4[] := v5[]
        return v4,v0,v1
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
    local nG0, D, _ok_12761, _condition_12762, __ok_12761_local_12787, _delta_12733, _start_12734, __start_12734_local_12802, _init_arg_12736, _D_bucket_12735, _ok_12743, _condition_12760, __delta_12733_local_12834, __ok_12743_local_12837, _bucket_12744, _remaining_12745, _condition_12750, _lo_12746, _hi_12747, _changed_12763, _D_prev_12764, _D_reached_12748, __lo_12746_local_12945, __hi_12747_local_12948, __changed_12763_local_12951, __bucket_12744_local_12972, __start_12734_local_12975, __delta_12733_local_12978, __remaining_12745_local_12981, _G_L_12737, _G_H_12740, _bucket_12751, _remaining_12752, _condition_12759, __delta_12733_local_12889, _lo_12753, _hi_12754, _changed_12766, _D_prev_12767, _D_reached_12755, __lo_12753_local_13048, __hi_12754_local_13051, __changed_12766_local_13054, _D_reached_heavy_12757, __bucket_12751_local_13088, __start_12734_local_13091, __delta_12733_local_13094, __remaining_12752_local_13097, _changed_12769, _D_prev_12770, D_new, __changed_12769_local_13120
    glam_args = (G, source, )
    nG0 = glam_size(G, 0)
    D = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(nG0[]))), Int(nG0[])))
    nG0 = glam_release!(nG0, glam_args)
    _ok_12761 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _condition_12762 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    __ok_12761_local_12787 = Finch.Scalar{true, Bool}(true)
    (_condition_12762, D, G, ) = kernel_c36cbbee01ef4e2dacb960a83ac66c4d(D, source, G, _ok_12761, _condition_12762, __ok_12761_local_12787, finch_size(G, 0), finch_size(G, 1))
    __ok_12761_local_12787 = glam_release!(__ok_12761_local_12787, glam_args)
    _ok_12761 = glam_release!(_ok_12761, glam_args)
    if _condition_12762[]
        _condition_12762 = glam_release!(_condition_12762, glam_args)
        _delta_12733 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        _start_12734 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        __start_12734_local_12802 = Finch.Scalar{Inf, Float64}(Inf)
        (_delta_12733, _start_12734, D, G, ) = kernel_063a5c4ac03142719814d208738aca93(D, G, _delta_12733, _start_12734, __start_12734_local_12802, finch_size(D, 0))
        __start_12734_local_12802 = glam_release!(__start_12734_local_12802, glam_args)
        _init_arg_12736 = glam_size(D, 0)
        _D_bucket_12735 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_12736[]))), Int(_init_arg_12736[])))
        _init_arg_12736 = glam_release!(_init_arg_12736, glam_args)
        _ok_12743 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        _condition_12760 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        __delta_12733_local_12834 = Finch.Scalar{0.0, Float64}(0.0)
        __ok_12743_local_12837 = Finch.Scalar{true, Bool}(true)
        (_D_bucket_12735, _condition_12760, _delta_12733, _start_12734, D, G, ) = kernel_099662bd29db4b229d8d94eed26d263c(G, _delta_12733, _D_bucket_12735, _start_12734, D, _ok_12743, _condition_12760, __delta_12733_local_12834, __ok_12743_local_12837, finch_size(G, 0), finch_size(G, 1))
        __delta_12733_local_12834 = glam_release!(__delta_12733_local_12834, glam_args)
        __ok_12743_local_12837 = glam_release!(__ok_12743_local_12837, glam_args)
        _ok_12743 = glam_release!(_ok_12743, glam_args)
        if _condition_12760[]
            _condition_12760 = glam_release!(_condition_12760, glam_args)
            _bucket_12744 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _remaining_12745 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _condition_12750 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (_bucket_12744, _condition_12750, _delta_12733, _start_12734, D, G, ) = kernel_050f77d8fc0641c3b3999b4e6a6237a2(_delta_12733, _start_12734, D, G, _bucket_12744, _remaining_12745, _condition_12750)
            _D_bucket_12735 = glam_release!(_D_bucket_12735, glam_args)
            _remaining_12745 = glam_release!(_remaining_12745, glam_args)
            while _condition_12750[]
                _condition_12750 = glam_release!(_condition_12750, glam_args)
                _lo_12746 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _hi_12747 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _changed_12763 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (_bucket_12744, _changed_12763, _delta_12733, _hi_12747, _lo_12746, _start_12734, D, G, ) = kernel_6adf33d59b204293ba87c861cf47e5be(_start_12734, _bucket_12744, _delta_12733, D, G, _lo_12746, _hi_12747, _changed_12763)
                while _changed_12763[]
                    _changed_12763 = glam_release!(_changed_12763, glam_args)
                    _D_prev_12764 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                    _D_bucket_12735 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                    _D_reached_12748 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), ))
                    _changed_12763 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __lo_12746_local_12945 = Finch.Scalar{0.0, Float64}(0.0)
                    __hi_12747_local_12948 = Finch.Scalar{0.0, Float64}(0.0)
                    __changed_12763_local_12951 = Finch.Scalar{false, Bool}(false)
                    (_bucket_12744, _changed_12763, _delta_12733, _hi_12747, _lo_12746, _start_12734, D, G, ) = kernel_1af4b725858143f5824542f674fafc5e(D, _lo_12746, _hi_12747, G, _bucket_12744, _delta_12733, _start_12734, _D_prev_12764, _D_bucket_12735, _D_reached_12748, _changed_12763, __lo_12746_local_12945, __hi_12747_local_12948, __changed_12763_local_12951, finch_size(D, 0))
                    __changed_12763_local_12951 = glam_release!(__changed_12763_local_12951, glam_args)
                    __hi_12747_local_12948 = glam_release!(__hi_12747_local_12948, glam_args)
                    __lo_12746_local_12945 = glam_release!(__lo_12746_local_12945, glam_args)
                    _D_bucket_12735 = glam_release!(_D_bucket_12735, glam_args)
                    _D_prev_12764 = glam_release!(_D_prev_12764, glam_args)
                    _D_reached_12748 = glam_release!(_D_reached_12748, glam_args)
                end
                _changed_12763 = glam_release!(_changed_12763, glam_args)
                _remaining_12745 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                _condition_12750 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                __bucket_12744_local_12972 = Finch.Scalar{0, Int64}(0)
                __start_12734_local_12975 = Finch.Scalar{Inf, Float64}(Inf)
                __delta_12733_local_12978 = Finch.Scalar{0.0, Float64}(0.0)
                __remaining_12745_local_12981 = Finch.Scalar{0, Int64}(0)
                (_bucket_12744, _condition_12750, _delta_12733, _start_12734, D, G, ) = kernel_a5e774aaf4644ba3aa0cb9f88a05bc7e(_bucket_12744, D, _start_12734, _delta_12733, G, _remaining_12745, _condition_12750, __bucket_12744_local_12972, __start_12734_local_12975, __delta_12733_local_12978, __remaining_12745_local_12981, finch_size(D, 0))
                __bucket_12744_local_12972 = glam_release!(__bucket_12744_local_12972, glam_args)
                __delta_12733_local_12978 = glam_release!(__delta_12733_local_12978, glam_args)
                __remaining_12745_local_12981 = glam_release!(__remaining_12745_local_12981, glam_args)
                __start_12734_local_12975 = glam_release!(__start_12734_local_12975, glam_args)
                _hi_12747 = glam_release!(_hi_12747, glam_args)
                _lo_12746 = glam_release!(_lo_12746, glam_args)
                _remaining_12745 = glam_release!(_remaining_12745, glam_args)
            end
            _condition_12750 = glam_release!(_condition_12750, glam_args)
            _bucket_12744 = glam_release!(_bucket_12744, glam_args)
            _delta_12733 = glam_release!(_delta_12733, glam_args)
            _start_12734 = glam_release!(_start_12734, glam_args)
        else
            _condition_12760 = glam_release!(_condition_12760, glam_args)
            _G_L_12737 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            _G_H_12740 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            _bucket_12751 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _remaining_12752 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _condition_12759 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            __delta_12733_local_12889 = Finch.Scalar{0.0, Float64}(0.0)
            (_D_bucket_12735, _G_H_12740, _G_L_12737, _bucket_12751, _condition_12759, _delta_12733, _start_12734, D, ) = kernel_2b2147ceef0045b6b42c16168003e2c9(_delta_12733, G, _D_bucket_12735, _start_12734, D, _G_L_12737, _G_H_12740, _bucket_12751, _remaining_12752, _condition_12759, __delta_12733_local_12889, finch_size(G, 0), finch_size(G, 1))
            __delta_12733_local_12889 = glam_release!(__delta_12733_local_12889, glam_args)
            _remaining_12752 = glam_release!(_remaining_12752, glam_args)
            while _condition_12759[]
                _condition_12759 = glam_release!(_condition_12759, glam_args)
                _lo_12753 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _hi_12754 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _changed_12766 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (_D_bucket_12735, _G_H_12740, _G_L_12737, _bucket_12751, _changed_12766, _delta_12733, _hi_12754, _lo_12753, _start_12734, D, ) = kernel_142a60f79cdb462b8dfc71ea91a34d18(_start_12734, _bucket_12751, _delta_12733, _D_bucket_12735, _G_H_12740, _G_L_12737, D, _lo_12753, _hi_12754, _changed_12766)
                while _changed_12766[]
                    _changed_12766 = glam_release!(_changed_12766, glam_args)
                    _D_bucket_12735 = glam_release!(_D_bucket_12735, glam_args)
                    _D_prev_12767 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                    _D_bucket_12735 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                    _D_reached_12755 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), ))
                    _changed_12766 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __lo_12753_local_13048 = Finch.Scalar{0.0, Float64}(0.0)
                    __hi_12754_local_13051 = Finch.Scalar{0.0, Float64}(0.0)
                    __changed_12766_local_13054 = Finch.Scalar{false, Bool}(false)
                    (_D_bucket_12735, _G_H_12740, _G_L_12737, _bucket_12751, _changed_12766, _delta_12733, _hi_12754, _lo_12753, _start_12734, D, ) = kernel_189174a25f15420d902ae411a71fd7bb(D, _lo_12753, _hi_12754, _G_L_12737, _G_H_12740, _bucket_12751, _delta_12733, _start_12734, _D_prev_12767, _D_bucket_12735, _D_reached_12755, _changed_12766, __lo_12753_local_13048, __hi_12754_local_13051, __changed_12766_local_13054, finch_size(D, 0))
                    __changed_12766_local_13054 = glam_release!(__changed_12766_local_13054, glam_args)
                    __hi_12754_local_13051 = glam_release!(__hi_12754_local_13051, glam_args)
                    __lo_12753_local_13048 = glam_release!(__lo_12753_local_13048, glam_args)
                    _D_prev_12767 = glam_release!(_D_prev_12767, glam_args)
                    _D_reached_12755 = glam_release!(_D_reached_12755, glam_args)
                end
                _changed_12766 = glam_release!(_changed_12766, glam_args)
                _D_reached_heavy_12757 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_H_12740, 1), ))
                _remaining_12752 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                _condition_12759 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                __bucket_12751_local_13088 = Finch.Scalar{0, Int64}(0)
                __start_12734_local_13091 = Finch.Scalar{Inf, Float64}(Inf)
                __delta_12733_local_13094 = Finch.Scalar{0.0, Float64}(0.0)
                __remaining_12752_local_13097 = Finch.Scalar{0, Int64}(0)
                (_D_bucket_12735, _G_H_12740, _G_L_12737, _bucket_12751, _condition_12759, _delta_12733, _start_12734, D, ) = kernel_e9035acc495045b6855d6b149a16d4b8(_D_bucket_12735, _G_H_12740, D, _bucket_12751, _start_12734, _delta_12733, _G_L_12737, _D_reached_heavy_12757, _remaining_12752, _condition_12759, __bucket_12751_local_13088, __start_12734_local_13091, __delta_12733_local_13094, __remaining_12752_local_13097, finch_size(_D_bucket_12735, 0), finch_size(_G_H_12740, 1))
                __bucket_12751_local_13088 = glam_release!(__bucket_12751_local_13088, glam_args)
                __delta_12733_local_13094 = glam_release!(__delta_12733_local_13094, glam_args)
                __remaining_12752_local_13097 = glam_release!(__remaining_12752_local_13097, glam_args)
                __start_12734_local_13091 = glam_release!(__start_12734_local_13091, glam_args)
                _D_reached_heavy_12757 = glam_release!(_D_reached_heavy_12757, glam_args)
                _hi_12754 = glam_release!(_hi_12754, glam_args)
                _lo_12753 = glam_release!(_lo_12753, glam_args)
                _remaining_12752 = glam_release!(_remaining_12752, glam_args)
            end
            _condition_12759 = glam_release!(_condition_12759, glam_args)
            _D_bucket_12735 = glam_release!(_D_bucket_12735, glam_args)
            _G_H_12740 = glam_release!(_G_H_12740, glam_args)
            _G_L_12737 = glam_release!(_G_L_12737, glam_args)
            _bucket_12751 = glam_release!(_bucket_12751, glam_args)
            _delta_12733 = glam_release!(_delta_12733, glam_args)
            _start_12734 = glam_release!(_start_12734, glam_args)
        end
    else
        _condition_12762 = glam_release!(_condition_12762, glam_args)
        _changed_12769 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (_changed_12769, D, G, ) = kernel_0f5cb431097e462496cb92d3d5a223dc(D, G, _changed_12769)
        while _changed_12769[]
            _changed_12769 = glam_release!(_changed_12769, glam_args)
            _D_prev_12770 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
            D_new = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
            _changed_12769 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            __changed_12769_local_13120 = Finch.Scalar{false, Bool}(false)
            (_changed_12769, D, G, ) = kernel_7fb658430b5146419292f534df0b9e16(D, G, _D_prev_12770, D_new, _changed_12769, __changed_12769_local_13120, finch_size(D, 0))
            __changed_12769_local_13120 = glam_release!(__changed_12769_local_13120, glam_args)
            _D_prev_12770 = glam_release!(_D_prev_12770, glam_args)
            D_new = glam_release!(D_new, glam_args)
        end
        _changed_12769 = glam_release!(_changed_12769, glam_args)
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
