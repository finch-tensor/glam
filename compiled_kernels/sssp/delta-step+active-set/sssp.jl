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
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), source :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #ok#778 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#779 :: FiberTensorFType(ElementLevelFType(fv=False)), ##ok#778_local#881 :: LocalScalarFType(_fill_value=StaticFill(np.True_), _element_type=finch.bool)
# produces: #condition#779, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(true, Bool[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Scalar{true, Bool}(true)
        v7 = 1
        v8 = 1
    Finch.@finch_kernel function kernel_2122e08e02be48d8a7d6c55adef61351(v0,v1,v2,v3,v4,v5,v7,v8)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#751 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##start#751_local#896 :: LocalScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: #delta#750, #start#751, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v4 = Finch.Scalar{Inf, Float64}(Inf)
        v5 = 1
    Finch.@finch_kernel function kernel_c1462b659e184b7b8bed30376a4d8875(v0,v1,v2,v3,v4,v5)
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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#752 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #start#751 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #ok#760 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#777 :: FiberTensorFType(ElementLevelFType(fv=False)), ##delta#750_local#919 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##ok#760_local#922 :: LocalScalarFType(_fill_value=StaticFill(np.True_), _element_type=finch.bool)
# produces: #D_bucket#752, #condition#777, #delta#750, #start#751, D, G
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
    Finch.@finch_kernel function kernel_ba3ba0a0764a4037b6d8bdaa4790a1f8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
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
# arguments: #D_bucket#752 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #delta#750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#751 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#761 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#762 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#767 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#752, #bucket#761, #condition#767, #delta#750, #start#751, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_520f639537b7443b900c036cfd774797(v0,v1,v2,v3,v4,v5,v6,v7)
        v5[] := 0
        v6[] := 1
        v7 .= false
        v7[] <<Finch.initwrite(false)>>= (v6[] > 0)
        return v0,v5,v7,v1,v2,v3,v4
    end
end)

# block kernel 4
# arguments: #start#751 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#761 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#790_alt#807 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #active#790 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#763 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#764 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #changed#780 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#790_alt#807, #active#790, #bucket#761, #changed#780, #delta#750, #hi#764, #lo#763, #start#751, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_4451c4fae7184a268b14fc46345b529e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v7[] := (v0[] + (v1[] * v2[]))
        v8[] := (v0[] + ((v1[] + 1) * v2[]))
        v9[] := true
        return v3,v4,v1,v9,v2,v8,v7,v0,v5,v6
    end
end)

# block kernel 5
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#763 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#764 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#790_alt#807 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #active#790 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#761 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#751 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_prev#781 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#752 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#765 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #changed#780 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#790_in_dense#809 :: FiberTensorFType(ElementLevelFType(fv=False)), ##lo#763_local#1047 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#764_local#1050 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##changed#780_local#1053 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##D_bucket#752_prev#789, ##active#790_alt#807, ##active#790_in_dense#809, #active#790, #bucket#761, #changed#780, #delta#750, #hi#764, #lo#763, #start#751, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Scalar{false, Bool}(false)
        v17 = 1
    Finch.@finch_kernel function kernel_72fc2eaf05ac4316b6199bee4a199b83(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v14 .= 0.0
        v14[] := v1[]
        v15 .= 0.0
        v15[] := v2[]
        v9 .= Inf
        v10 .= Inf
        for v25 = 1:v17
            let v26 = v0[v25]
                v9[v25] <<Finch.initwrite(Inf)>>= v26
                v10[v25] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v26 >= v14[]),(v26 < v15[])),v26,Inf)
            end
        end
        v11 .= Inf
        for v27 = 1:v17
            let v28 = v10[v27]
                if !isequal(v28,Inf)
                    for v29 = 1:v17
                        let v30 = v3[v29,v27]
                            if !isequal((v28 + v30),Inf)
                                v11[v29] <<min>>= (v28 + v30)
                            end
                        end
                    end
                end
            end
        end
        for v31 = 1:v17
            v0[v31] <<min>>= v11[v31]
        end
        v16 .= false
        for v32 = 1:v17
            v16[] |= !isequal(v0[v32],v9[v32])
        end
        v13[] := true
        v12 .= false
        v12[] := v16[]
        return v10,v4,v13,v5,v6,v12,v7,v2,v1,v8,v0,v3
    end
end)

# block kernel 6
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#763 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#764 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#752_prev#789 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#790_alt#807 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #active#790 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#761 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#751 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#781 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#752 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##lo#763_local#1126 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#764_local#1129 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ##D_bucket#752_prev#789, ##active#790_alt#807, #D_bucket#752, #D_prev#781, #active#790, #bucket#761, #delta#750, #hi#764, #lo#763, #start#751, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = 1
    Finch.@finch_kernel function kernel_42199908fc2e48ee8f3af66fc29cac9b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v12 .= 0.0
        v12[] := v1[]
        v13 .= 0.0
        v13[] := v2[]
        v10 .= Inf
        v11 .= Inf
        for v22 = 1:v14
            let v23 = v0[v22]
                v10[v22] <<Finch.initwrite(Inf)>>= v23
                v11[v22] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v23 >= v12[]),(v23 < v13[])),v23,Inf)
            end
        end
        return v3,v4,v11,v10,v5,v6,v7,v2,v1,v8,v0,v9
    end
end)

# block kernel 7
# arguments: ##D_bucket#752_stored#813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#790_size#812 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_bucket#752_prev#789 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#790_alt#807 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#752 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#781 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#790 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#761 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#764 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#763 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#751 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#790_est#814 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#790_use_dense#811 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#752_prev#789, ##active#790_alt#807, ##active#790_use_dense#811, #D_bucket#752, #D_prev#781, #active#790, #bucket#761, #delta#750, #hi#764, #lo#763, #start#751, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_92038328790d433991758a2f597fbbbb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14[] := min(v0[],v1[])
        v15[] := (v14[] > (0.04 * v1[]))
        return v2,v3,v15,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 8
# arguments: ##D_bucket#752_prev#789 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#752 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#790_alt#807 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#781 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#761 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#764 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#763 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#751 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#790 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#790_nnz_count#810 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#790_nnz_count#810_local#1230 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##active#790_alt#807, #D_bucket#752, #D_prev#781, #active#790, #bucket#761, #delta#750, #hi#764, #lo#763, #start#751, D, G, ##active#790_nnz_count#810
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = 1
    Finch.@finch_kernel function kernel_afe258d5f6824f1abbeff29299308ab9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v11 .= Inf
        v13 .= 0
        for v22 = 1:v14
            let v23 = v1[v22]
                let v24 = v0[v22]
                    v11[v22] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v24,v23),v23,Inf)
                    v13[] += !isequal(ifelse(!isequal(v24,v23),v23,Inf),Inf)
                end
            end
        end
        v12 .= 0
        v12[] := v13[]
        return v2,v1,v3,v11,v4,v5,v6,v7,v8,v9,v10,v12
    end
end)

# block kernel 9
# arguments: ##active#790_stored#815 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#790_size#816 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#790_alt#807 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#752 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#781 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#790 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#761 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#764 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#763 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#751 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#790_use_dense#811 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#790_to_sparse#817 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#790_alt#807, ##active#790_to_sparse#817, ##active#790_use_dense#811, #D_bucket#752, #D_prev#781, #active#790, #bucket#761, #delta#750, #hi#764, #lo#763, #start#751, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_84d188dcfc2f4399ae944b399c12ce4e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v13[] := (v0[] > (0.04 * v1[]))
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= !(v13[])
        return v2,v14,v13,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 10
# arguments: #active#790 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#790_use_dense#811 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#752 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#781 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#761 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#764 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#763 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#751 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#790_alt#807 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##active#790_alt#807, ##active#790_use_dense#811, #D_bucket#752, #D_prev#781, #active#790, #bucket#761, #delta#750, #hi#764, #lo#763, #start#751, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = 1
    Finch.@finch_kernel function kernel_e9e46725f03f4dc89c326c7fc21edf24(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11 .= Inf
        for v19 = 1:v12
            let v20 = v0[v19]
                if !isequal(v20,Inf)
                    v11[v19] <<Finch.initwrite(Inf)>>= v20
                end
            end
        end
        return v11,v1,v2,v3,v0,v4,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 11
# arguments: ##D_bucket#752_prev#789 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#752 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#790_use_dense#811 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#781 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#790 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#761 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#764 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#763 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#751 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#790_alt#807 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##active#790_alt#807, ##active#790_use_dense#811, #D_bucket#752, #D_prev#781, #active#790, #bucket#761, #delta#750, #hi#764, #lo#763, #start#751, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = 1
    Finch.@finch_kernel function kernel_69ad1983191e4d27a7b06f6761408087(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12 .= Inf
        for v21 = 1:v13
            let v22 = v1[v21]
                let v23 = v0[v21]
                    if !isequal(ifelse(!isequal(v23,v22),v22,Inf),Inf)
                        v12[v21] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v23,v22),v22,Inf)
                    end
                end
            end
        end
        return v12,v2,v1,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 12
# arguments: ##active#790_use_dense#811 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#752 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#790_alt#807 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#781 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#790 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#761 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#764 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#763 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#751 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#790_in_dense#809 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#752_prev#789 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#752_prev#789, ##active#790_alt#807, ##active#790_in_dense#809, ##active#790_use_dense#811, #D_prev#781, #active#790, #bucket#761, #delta#750, #hi#764, #lo#763, #start#751, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = 1
    Finch.@finch_kernel function kernel_6c350e2b9e2a44bf9aec6b348a9e4609(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= v0[]
        v13 .= Inf
        for v22 = 1:v14
            v13[v22] <<Finch.initwrite(Inf)>>= v1[v22]
        end
        return v13,v2,v12,v0,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 13
# arguments: #active#790 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#752_prev#789 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#790_alt#807 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#790_in_dense#809 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#781 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#761 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#764 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#763 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#751 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#765 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#752_prev#789, ##active#790_alt#807, ##active#790_in_dense#809, #D_prev#781, #D_reached#765, #active#790, #bucket#761, #delta#750, #hi#764, #lo#763, #start#751, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_f7f32608267745c189249a63e8df1d58(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v15)
        v12 .= Inf
        for v21 = 1:v13
            let v22 = v0[v21]
                if !isequal(v22,Inf)
                    for v23 = 1:v15
                        let v24 = v1[v23,v21]
                            if !isequal((v22 + v24),Inf)
                                v12[v23] <<min>>= (v22 + v24)
                            end
                        end
                    end
                end
            end
        end
        return v2,v3,v4,v5,v12,v0,v6,v7,v8,v9,v10,v11,v1
    end
end)

# block kernel 14
# arguments: ##active#790_alt#807 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#752_prev#789 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#790_in_dense#809 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#781 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#790 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#761 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#764 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#763 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#751 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#765 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#752_prev#789, ##active#790_alt#807, ##active#790_in_dense#809, #D_prev#781, #D_reached#765, #active#790, #bucket#761, #delta#750, #hi#764, #lo#763, #start#751, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_32bd66e2e75a40cdb11272f4a407d14c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v15)
        v12 .= Inf
        for v21 = 1:v13
            let v22 = v0[v21]
                if !isequal(v22,Inf)
                    for v23 = 1:v15
                        let v24 = v1[v23,v21]
                            if !isequal((v22 + v24),Inf)
                                v12[v23] <<min>>= (v22 + v24)
                            end
                        end
                    end
                end
            end
        end
        return v2,v0,v3,v4,v12,v5,v6,v7,v8,v9,v10,v11,v1
    end
end)

# block kernel 15
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#765 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#781 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#752_prev#789 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#790_alt#807 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#790_in_dense#809 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#790 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#761 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#764 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#763 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#751 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#780 :: FiberTensorFType(ElementLevelFType(fv=False)), ##changed#780_local#1484 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##D_bucket#752_prev#789, ##active#790_alt#807, ##active#790_in_dense#809, #active#790, #bucket#761, #changed#780, #delta#750, #hi#764, #lo#763, #start#751, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Scalar{false, Bool}(false)
        v15 = 1
    Finch.@finch_kernel function kernel_ffdb85e4eaa84290a16460fe7773d14e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        for v23 = 1:v15
            v0[v23] <<min>>= v1[v23]
        end
        v14 .= false
        for v24 = 1:v15
            v14[] |= !isequal(v0[v24],v2[v24])
        end
        v13 .= false
        v13[] := v14[]
        return v3,v4,v5,v6,v7,v13,v8,v9,v10,v11,v0,v12
    end
end)

# block kernel 16
# arguments: ##active#790_in_dense#809 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#790_alt#807 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #active#790 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#761 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#751 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#790_in_alt#818 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#790_alt#807, ##active#790_in_alt#818, #active#790, #bucket#761, #delta#750, #start#751, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_7c67ce6472844a44aa0797c2923db91c(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v8 .= false
        v8[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v8,v2,v3,v4,v5,v6,v7
    end
end)

# block kernel 17
# arguments: ##active#790_alt#807 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #bucket#761 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#751 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#790 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#790_nnz_count#810 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#790_nnz_count#810_local#1509 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##active#790_alt#807, #active#790, #bucket#761, #delta#750, #start#751, D, G, ##active#790_nnz_count#810
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = 1
    Finch.@finch_kernel function kernel_7b69e856ca3747e0ad79776899f81765(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v6 .= Inf
        v8 .= 0
        for v14 = 1:v9
            let v15 = v0[v14]
                v6[v14] <<Finch.initwrite(Inf)>>= v15
                v8[] += !isequal(v15,Inf)
            end
        end
        v7 .= 0
        v7[] := v8[]
        return v0,v6,v1,v2,v3,v4,v5,v7
    end
end)

# block kernel 18
# arguments: #bucket#761 :: FiberTensorFType(ElementLevelFType(fv=0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #start#751 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#790_alt#807 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #active#790 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #remaining#762 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#767 :: FiberTensorFType(ElementLevelFType(fv=False)), ##bucket#761_local#1080 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64), ##start#751_local#1083 :: LocalScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64), ##delta#750_local#1086 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##remaining#762_local#1089 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##active#790_alt#807, #active#790, #bucket#761, #condition#767, #delta#750, #start#751, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Scalar{Inf, Float64}(Inf)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = 1
    Finch.@finch_kernel function kernel_9be78cfc8fee4ef78550d00003c36338(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v9 .= 0
        v9[] := v0[]
        v10 .= Inf
        v10[] := v2[]
        v11 .= 0.0
        v11[] := v3[]
        v9[] += 1
        v12 .= 0
        for v18 = 1:v13
            let v19 = v1[v18]
                v12[] += Finch.and((v19 >= (v10[] + (v9[] * v11[]))),!isequal(v19,Inf))
            end
        end
        v8 .= false
        v8[] <<Finch.initwrite(false)>>= (v12[] > 0)
        v0 .= 0
        v0[] := v9[]
        return v4,v5,v0,v8,v3,v2,v1,v6
    end
end)

# block kernel 19
# arguments: #delta#750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#752 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #start#751 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#754 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#757 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#768 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#769 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#776 :: FiberTensorFType(ElementLevelFType(fv=False)), ##delta#750_local#977 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: #D_bucket#752, #G_H#757, #G_L#754, #bucket#768, #condition#776, #delta#750, #start#751, D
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
    Finch.@finch_kernel function kernel_780222fe571c48f18eb25ee9eb44c6d0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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

# block kernel 20
# arguments: #start#751 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#768 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#752 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#757 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#754 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#770 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#771 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #changed#783 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#752, #G_H#757, #G_L#754, #bucket#768, #changed#783, #delta#750, #hi#771, #lo#770, #start#751, D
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
    Finch.@finch_kernel function kernel_dc78acb2ff084b7f9d0462c50c8004b2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v7[] := (v0[] + (v1[] * v2[]))
        v8[] := (v0[] + ((v1[] + 1) * v2[]))
        v9[] := true
        return v3,v4,v5,v1,v9,v2,v8,v7,v0,v6
    end
end)

# block kernel 21
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#770 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#771 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#757 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#754 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#768 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#751 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_prev#784 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#752 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##lo#770_local#1567 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#771_local#1570 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: #D_bucket#752, #D_prev#784, #G_H#757, #G_L#754, #bucket#768, #delta#750, #hi#771, #lo#770, #start#751, D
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
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = 1
    Finch.@finch_kernel function kernel_821c93a7d67241928e7a20fcfa1aadca(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v10 .= 0.0
        v10[] := v1[]
        v11 .= 0.0
        v11[] := v2[]
        v8 .= Inf
        v9 .= Inf
        for v19 = 1:v12
            let v20 = v0[v19]
                v8[v19] <<Finch.initwrite(Inf)>>= v20
                v9[v19] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v20 >= v10[]),(v20 < v11[])),v20,Inf)
            end
        end
        return v9,v8,v3,v4,v5,v6,v2,v1,v7,v0
    end
end)

# block kernel 22
# arguments: #D_bucket#752 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#784 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#757 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#754 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#768 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#771 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #init_arg#801 :: FiberTensorFType(ElementLevelFType(fv=0)), #lo#770 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#751 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#752_prev#791 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#752_prev#791, #D_bucket#752, #D_prev#784, #G_H#757, #G_L#754, #bucket#768, #delta#750, #hi#771, #init_arg#801, #lo#770, #start#751, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = 1
    Finch.@finch_kernel function kernel_d9f318a7f53d495f92cec3e6b16107e4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11 .= Inf
        for v20 = 1:v12
            v11[v20] <<Finch.initwrite(Inf)>>= v0[v20]
        end
        return v11,v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 23
# arguments: #D_bucket#752 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#754 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#784 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#752_prev#791 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#757 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#792 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#768 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#771 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#770 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#751 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_reached#772 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #changed#783 :: FiberTensorFType(ElementLevelFType(fv=False)), ##changed#783_local#1648 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##D_bucket#752_prev#791, #D_bucket#752, #G_H#757, #G_L#754, #active#792, #bucket#768, #changed#783, #delta#750, #hi#771, #lo#770, #start#751, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Scalar{false, Bool}(false)
        v15 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_8b5d59fd7a9146e7835aab65d5cff69a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17)
        v12 .= Inf
        for v25 = 1:v15
            let v26 = v0[v25]
                if !isequal(v26,Inf)
                    for v27 = 1:v17
                        let v28 = v1[v27,v25]
                            if !isequal((v26 + v28),Inf)
                                v12[v27] <<min>>= (v26 + v28)
                            end
                        end
                    end
                end
            end
        end
        for v29 = 1:v17
            v2[v29] <<min>>= v12[v29]
        end
        v14 .= false
        for v30 = 1:v17
            v14[] |= !isequal(v2[v30],v3[v30])
        end
        v13 .= false
        v13[] := v14[]
        return v4,v0,v5,v1,v6,v7,v13,v8,v9,v10,v11,v2
    end
end)

# block kernel 24
# arguments: ##D_bucket#752_prev#791 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#792_alt#819 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#752 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#757 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#754 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#792 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#768 :: FiberTensorFType(ElementLevelFType(fv=0)), #changed#783 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#771 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#770 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#751 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#792_in_dense#821 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#752_prev#791, ##active#792_alt#819, ##active#792_in_dense#821, #D_bucket#752, #G_H#757, #G_L#754, #active#792, #bucket#768, #changed#783, #delta#750, #hi#771, #lo#770, #start#751, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_b9bdbfaf873a4e8e943a221968e499fb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13[] := true
        return v0,v1,v13,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 25
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#770 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#771 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#752_prev#791 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#792_alt#819 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#757 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#754 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#792 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#768 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#751 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_prev#784 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#752 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##lo#770_local#1726 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#771_local#1729 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ##D_bucket#752_prev#791, ##active#792_alt#819, #D_bucket#752, #D_prev#784, #G_H#757, #G_L#754, #active#792, #bucket#768, #delta#750, #hi#771, #lo#770, #start#751, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = 1
    Finch.@finch_kernel function kernel_21b9c2b0ea3a426ebdacbe9a756ed85c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v13 .= 0.0
        v13[] := v1[]
        v14 .= 0.0
        v14[] := v2[]
        v11 .= Inf
        v12 .= Inf
        for v25 = 1:v15
            let v26 = v0[v25]
                v11[v25] <<Finch.initwrite(Inf)>>= v26
                v12[v25] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v26 >= v13[]),(v26 < v14[])),v26,Inf)
            end
        end
        return v3,v4,v12,v11,v5,v6,v7,v8,v9,v2,v1,v10,v0
    end
end)

# block kernel 26
# arguments: ##D_bucket#752_stored#825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#792_size#824 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_bucket#752_prev#791 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#792_alt#819 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#752 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#784 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#757 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#754 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#792 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#768 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#771 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#770 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#751 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#792_est#826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#792_use_dense#823 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#752_prev#791, ##active#792_alt#819, ##active#792_use_dense#823, #D_bucket#752, #D_prev#784, #G_H#757, #G_L#754, #active#792, #bucket#768, #delta#750, #hi#771, #lo#770, #start#751, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_94a65bcb19ca4029bbc20936c2370b65(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15[] := min(v0[],v1[])
        v16[] := (v15[] > (0.04 * v1[]))
        return v2,v3,v16,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 27
# arguments: ##D_bucket#752_prev#791 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#752 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#792_alt#819 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#784 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#757 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#754 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#768 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#771 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#770 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#751 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#792 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#792_nnz_count#822 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#792_nnz_count#822_local#1839 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##active#792_alt#819, #D_bucket#752, #D_prev#784, #G_H#757, #G_L#754, #active#792, #bucket#768, #delta#750, #hi#771, #lo#770, #start#751, D, ##active#792_nnz_count#822
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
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
    Finch.@finch_kernel function kernel_9c081a2a113a49069bee22cb9f882b59(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v12 .= Inf
        v14 .= 0
        for v25 = 1:v15
            let v26 = v1[v25]
                let v27 = v0[v25]
                    v12[v25] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v27,v26),v26,Inf)
                    v14[] += !isequal(ifelse(!isequal(v27,v26),v26,Inf),Inf)
                end
            end
        end
        v13 .= 0
        v13[] := v14[]
        return v2,v1,v3,v4,v5,v12,v6,v7,v8,v9,v10,v11,v13
    end
end)

# block kernel 28
# arguments: ##active#792_stored#827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#792_size#828 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#792_alt#819 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#752 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#784 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#757 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#754 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#792 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#768 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#771 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#770 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#751 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#792_use_dense#823 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#792_to_sparse#829 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#792_alt#819, ##active#792_to_sparse#829, ##active#792_use_dense#823, #D_bucket#752, #D_prev#784, #G_H#757, #G_L#754, #active#792, #bucket#768, #delta#750, #hi#771, #lo#770, #start#751, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_d8254de103c34cd6b651817b9edfe917(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14[] := (v0[] > (0.04 * v1[]))
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= !(v14[])
        return v2,v15,v14,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 29
# arguments: #active#792 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#792_use_dense#823 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#752 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#784 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#757 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#754 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#768 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#771 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#770 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#751 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#792_alt#819 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##active#792_alt#819, ##active#792_use_dense#823, #D_bucket#752, #D_prev#784, #G_H#757, #G_L#754, #active#792, #bucket#768, #delta#750, #hi#771, #lo#770, #start#751, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = 1
    Finch.@finch_kernel function kernel_99b5e7d704234b09b690dae570c139ae(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12 .= Inf
        for v22 = 1:v13
            let v23 = v0[v22]
                if !isequal(v23,Inf)
                    v12[v22] <<Finch.initwrite(Inf)>>= v23
                end
            end
        end
        return v12,v1,v2,v3,v4,v5,v0,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 30
# arguments: ##D_bucket#752_prev#791 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#752 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#792_use_dense#823 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#784 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#757 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#754 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#792 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#768 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#771 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#770 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#751 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#792_alt#819 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##active#792_alt#819, ##active#792_use_dense#823, #D_bucket#752, #D_prev#784, #G_H#757, #G_L#754, #active#792, #bucket#768, #delta#750, #hi#771, #lo#770, #start#751, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = 1
    Finch.@finch_kernel function kernel_af21631430924a479241cee078509cae(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v13 .= Inf
        for v24 = 1:v14
            let v25 = v1[v24]
                let v26 = v0[v24]
                    if !isequal(ifelse(!isequal(v26,v25),v25,Inf),Inf)
                        v13[v24] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v26,v25),v25,Inf)
                    end
                end
            end
        end
        return v13,v2,v1,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 31
# arguments: ##active#792_use_dense#823 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#752 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#792_alt#819 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#784 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#757 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#754 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#792 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#768 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#771 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#770 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#751 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#792_in_dense#821 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#752_prev#791 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#752_prev#791, ##active#792_alt#819, ##active#792_in_dense#821, ##active#792_use_dense#823, #D_bucket#752, #D_prev#784, #G_H#757, #G_L#754, #active#792, #bucket#768, #delta#750, #hi#771, #lo#770, #start#751, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = 1
    Finch.@finch_kernel function kernel_497bf21c5e064cdd9553f615ee234992(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= v0[]
        v14 .= Inf
        for v25 = 1:v15
            v14[v25] <<Finch.initwrite(Inf)>>= v1[v25]
        end
        return v14,v2,v13,v0,v1,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 32
# arguments: #active#792 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#754 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#752_prev#791 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#792_alt#819 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#792_in_dense#821 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#752 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#784 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#757 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#768 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#771 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#770 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#751 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#772 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#752_prev#791, ##active#792_alt#819, ##active#792_in_dense#821, #D_bucket#752, #D_prev#784, #D_reached#772, #G_H#757, #G_L#754, #active#792, #bucket#768, #delta#750, #hi#771, #lo#770, #start#751, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_eb726ef40b404094b85ae9539ce128a7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17)
        v14 .= Inf
        for v26 = 1:v15
            let v27 = v0[v26]
                if !isequal(v27,Inf)
                    for v28 = 1:v17
                        let v29 = v1[v28,v26]
                            if !isequal((v27 + v29),Inf)
                                v14[v28] <<min>>= (v27 + v29)
                            end
                        end
                    end
                end
            end
        end
        return v2,v3,v4,v5,v6,v14,v7,v1,v0,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 33
# arguments: ##active#792_alt#819 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_L#754 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#752_prev#791 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#792_in_dense#821 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#752 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#784 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#757 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#792 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#768 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#771 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#770 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#751 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#772 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#752_prev#791, ##active#792_alt#819, ##active#792_in_dense#821, #D_bucket#752, #D_prev#784, #D_reached#772, #G_H#757, #G_L#754, #active#792, #bucket#768, #delta#750, #hi#771, #lo#770, #start#751, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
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
    Finch.@finch_kernel function kernel_a5a2a43fe7214a5d8a0a99182bcc5c76(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17)
        v14 .= Inf
        for v26 = 1:v15
            let v27 = v0[v26]
                if !isequal(v27,Inf)
                    for v28 = 1:v17
                        let v29 = v1[v28,v26]
                            if !isequal((v27 + v29),Inf)
                                v14[v28] <<min>>= (v27 + v29)
                            end
                        end
                    end
                end
            end
        end
        return v2,v0,v3,v4,v5,v14,v6,v1,v7,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 34
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#772 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#784 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#752_prev#791 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#792_alt#819 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#792_in_dense#821 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#752 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#757 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#754 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#792 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#768 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#771 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#770 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#751 :: FiberTensorFType(ElementLevelFType(fv=inf)), #changed#783 :: FiberTensorFType(ElementLevelFType(fv=False)), ##changed#783_local#2130 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##D_bucket#752_prev#791, ##active#792_alt#819, ##active#792_in_dense#821, #D_bucket#752, #G_H#757, #G_L#754, #active#792, #bucket#768, #changed#783, #delta#750, #hi#771, #lo#770, #start#751, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Scalar{false, Bool}(false)
        v17 = 1
    Finch.@finch_kernel function kernel_bf93d2bd18484d6a87484225484492fc(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        for v28 = 1:v17
            v0[v28] <<min>>= v1[v28]
        end
        v16 .= false
        for v29 = 1:v17
            v16[] |= !isequal(v0[v29],v2[v29])
        end
        v15 .= false
        v15[] := v16[]
        return v3,v4,v5,v6,v7,v8,v9,v10,v15,v11,v12,v13,v14,v0
    end
end)

# block kernel 35
# arguments: ##active#792_in_dense#821 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#752 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#757 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#754 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#768 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#751 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#792_in_alt#830 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#792_in_alt#830, #D_bucket#752, #G_H#757, #G_L#754, #bucket#768, #delta#750, #start#751, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_4729819c968b4067828287d31c4e8b0c(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v8 .= false
        v8[] <<Finch.initwrite(false)>>= !(v0[])
        return v8,v1,v2,v3,v4,v5,v6,v7
    end
end)

# block kernel 36
# arguments: #D_bucket#752 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#757 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#754 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#768 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #init_arg#803 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#751 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#752_prev#793 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#752_prev#793, #D_bucket#752, #G_H#757, #G_L#754, #bucket#768, #delta#750, #init_arg#803, #start#751, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = 1
    Finch.@finch_kernel function kernel_eea1d75967b04386a76c73ef1d9b3e42(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v8 .= Inf
        for v16 = 1:v9
            v8[v16] <<Finch.initwrite(Inf)>>= v0[v16]
        end
        return v8,v0,v1,v2,v3,v4,v5,v6,v7
    end
end)

# block kernel 37
# arguments: #D_bucket#752 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#757 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#768 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#751 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#752_prev#793 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#754 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#794 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #init_arg#803 :: FiberTensorFType(ElementLevelFType(fv=0)), #D_reached_heavy#774 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #remaining#769 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#776 :: FiberTensorFType(ElementLevelFType(fv=False)), ##bucket#768_local#2198 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64), ##start#751_local#2201 :: LocalScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64), ##delta#750_local#2204 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##remaining#769_local#2207 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##D_bucket#752_prev#793, #D_bucket#752, #G_H#757, #G_L#754, #active#794, #bucket#768, #condition#776, #delta#750, #init_arg#803, #start#751, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Scalar{Inf, Float64}(Inf)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Scalar{0, Int64}(0)
        v17 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_8d1eeb96378e4f26a29fbdab736d33cb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v19)
        v13 .= 0
        v13[] := v3[]
        v14 .= Inf
        v14[] := v4[]
        v15 .= 0.0
        v15[] := v5[]
        v10 .= Inf
        for v26 = 1:v17
            let v27 = v0[v26]
                if !isequal(v27,Inf)
                    for v28 = 1:v19
                        let v29 = v1[v28,v26]
                            if !isequal((v27 + v29),Inf)
                                v10[v28] <<min>>= (v27 + v29)
                            end
                        end
                    end
                end
            end
        end
        for v30 = 1:v19
            v2[v30] <<min>>= v10[v30]
        end
        v13[] += 1
        v16 .= 0
        for v31 = 1:v19
            let v32 = v2[v31]
                v16[] += Finch.and((v32 >= (v14[] + (v13[] * v15[]))),!isequal(v32,Inf))
            end
        end
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= (v16[] > 0)
        v3 .= 0
        v3[] := v13[]
        return v6,v0,v1,v7,v8,v3,v12,v5,v9,v4,v2
    end
end)

# block kernel 38
# arguments: ##D_bucket#752_prev#793 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#794_alt#842 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#752 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#757 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#754 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#792 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#794 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#768 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#776 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#751 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#794_in_dense#844 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#752_prev#793, ##active#794_alt#842, ##active#794_in_dense#844, #D_bucket#752, #G_H#757, #G_L#754, #active#792, #active#794, #bucket#768, #condition#776, #delta#750, #start#751, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_c2a38558d75a43b9ab0346d69dc657b5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12[] := true
        return v0,v1,v12,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 39
# arguments: #start#751 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#768 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#752_prev#793 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#792_alt#831 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#794_alt#842 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#752 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#757 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#754 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#792 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#794 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#770 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#771 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #changed#783 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#752_prev#793, ##active#792_alt#831, ##active#794_alt#842, #D_bucket#752, #G_H#757, #G_L#754, #active#792, #active#794, #bucket#768, #changed#783, #delta#750, #hi#771, #lo#770, #start#751, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_a5ee16f2394241eeafe2e74775ed085d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v12[] := (v0[] + (v1[] * v2[]))
        v13[] := (v0[] + ((v1[] + 1) * v2[]))
        v14[] := true
        return v3,v4,v5,v6,v7,v8,v9,v10,v1,v14,v2,v13,v12,v0,v11
    end
end)

# block kernel 40
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#770 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#771 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#754 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#752_prev#793 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#792_alt#831 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#794_alt#842 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#757 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#792 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#794 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#768 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#751 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_prev#784 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#752 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#752_prev#791 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#772 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #changed#783 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#792_in_dense#833 :: FiberTensorFType(ElementLevelFType(fv=False)), ##lo#770_local#2353 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#771_local#2356 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##changed#783_local#2359 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##D_bucket#752_prev#791, ##D_bucket#752_prev#793, ##active#792_alt#831, ##active#792_in_dense#833, ##active#794_alt#842, #D_bucket#752, #G_H#757, #G_L#754, #active#792, #active#794, #bucket#768, #changed#783, #delta#750, #hi#771, #lo#770, #start#751, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = Finch.Scalar{0.0, Float64}(0.0)
        v20 = Finch.Scalar{0.0, Float64}(0.0)
        v21 = Finch.Scalar{false, Bool}(false)
        v22 = 1
    Finch.@finch_kernel function kernel_214d47b5e108401b83faa6743160b9c2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v19 .= 0.0
        v19[] := v1[]
        v20 .= 0.0
        v20[] := v2[]
        v13 .= Inf
        v14 .= Inf
        for v36 = 1:v22
            let v37 = v0[v36]
                v13[v36] <<Finch.initwrite(Inf)>>= v37
                v14[v36] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v37 >= v19[]),(v37 < v20[])),v37,Inf)
            end
        end
        v15 .= Inf
        v16 .= Inf
        for v38 = 1:v22
            let v39 = v14[v38]
                v15[v38] <<Finch.initwrite(Inf)>>= v39
                if !isequal(v39,Inf)
                    for v40 = 1:v22
                        let v41 = v3[v40,v38]
                            if !isequal((v39 + v41),Inf)
                                v16[v40] <<min>>= (v39 + v41)
                            end
                        end
                    end
                end
            end
        end
        for v42 = 1:v22
            v0[v42] <<min>>= v16[v42]
        end
        v21 .= false
        for v43 = 1:v22
            v21[] |= !isequal(v0[v43],v13[v43])
        end
        v18[] := true
        v17 .= false
        v17[] := v21[]
        return v15,v4,v5,v18,v6,v14,v7,v3,v8,v9,v10,v17,v11,v2,v1,v12,v0
    end
end)

# block kernel 41
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#770 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#771 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#752_prev#791 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#752_prev#793 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#792_alt#831 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#794_alt#842 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#757 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#754 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#792 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#794 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#768 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#751 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_prev#784 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#752 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##lo#770_local#2409 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#771_local#2412 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ##D_bucket#752_prev#791, ##D_bucket#752_prev#793, ##active#792_alt#831, ##active#794_alt#842, #D_bucket#752, #D_prev#784, #G_H#757, #G_L#754, #active#792, #active#794, #bucket#768, #delta#750, #hi#771, #lo#770, #start#751, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Scalar{0.0, Float64}(0.0)
        v17 = Finch.Scalar{0.0, Float64}(0.0)
        v18 = 1
    Finch.@finch_kernel function kernel_fba586d5f77948d48de5858edbf65d7c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v16 .= 0.0
        v16[] := v1[]
        v17 .= 0.0
        v17[] := v2[]
        v14 .= Inf
        v15 .= Inf
        for v31 = 1:v18
            let v32 = v0[v31]
                v14[v31] <<Finch.initwrite(Inf)>>= v32
                v15[v31] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v32 >= v16[]),(v32 < v17[])),v32,Inf)
            end
        end
        return v3,v4,v5,v6,v15,v14,v7,v8,v9,v10,v11,v12,v2,v1,v13,v0
    end
end)

# block kernel 42
# arguments: ##D_bucket#752_stored#836 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#792_size#835 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_bucket#752_prev#791 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#752_prev#793 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#792_alt#831 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#794_alt#842 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#752 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#784 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#757 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#754 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#792 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#794 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#768 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#771 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#770 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#751 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#792_est#837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#792_use_dense#834 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#752_prev#791, ##D_bucket#752_prev#793, ##active#792_alt#831, ##active#792_use_dense#834, ##active#794_alt#842, #D_bucket#752, #D_prev#784, #G_H#757, #G_L#754, #active#792, #active#794, #bucket#768, #delta#750, #hi#771, #lo#770, #start#751, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_a9e922c8ca8a47efbc572a1d54f30400(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v18[] := min(v0[],v1[])
        v19[] := (v18[] > (0.04 * v1[]))
        return v2,v3,v4,v19,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17
    end
end)

# block kernel 43
# arguments: ##D_bucket#752_prev#791 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#752 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#752_prev#793 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#792_alt#831 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#794_alt#842 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#784 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#757 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#754 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#794 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#768 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#771 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#770 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#751 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#792 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#792_nnz_count#822 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#792_nnz_count#822_local#2555 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##D_bucket#752_prev#793, ##active#792_alt#831, ##active#794_alt#842, #D_bucket#752, #D_prev#784, #G_H#757, #G_L#754, #active#792, #active#794, #bucket#768, #delta#750, #hi#771, #lo#770, #start#751, D, ##active#792_nnz_count#822
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Scalar{0, Int64}(0)
        v18 = 1
    Finch.@finch_kernel function kernel_fc8cabe3b9c44fa7861bff058e35eb3b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v15 .= Inf
        v17 .= 0
        for v31 = 1:v18
            let v32 = v1[v31]
                let v33 = v0[v31]
                    v15[v31] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v33,v32),v32,Inf)
                    v17[] += !isequal(ifelse(!isequal(v33,v32),v32,Inf),Inf)
                end
            end
        end
        v16 .= 0
        v16[] := v17[]
        return v2,v3,v4,v1,v5,v6,v7,v15,v8,v9,v10,v11,v12,v13,v14,v16
    end
end)

# block kernel 44
# arguments: ##active#792_stored#838 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#792_size#839 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_bucket#752_prev#793 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#792_alt#831 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#794_alt#842 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#752 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#784 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#757 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#754 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#792 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#794 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#768 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#771 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#770 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#751 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#792_use_dense#834 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#792_to_sparse#840 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#752_prev#793, ##active#792_alt#831, ##active#792_to_sparse#840, ##active#792_use_dense#834, ##active#794_alt#842, #D_bucket#752, #D_prev#784, #G_H#757, #G_L#754, #active#792, #active#794, #bucket#768, #delta#750, #hi#771, #lo#770, #start#751, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_e054ce26be08453da682dfde0fb5bb42(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17[] := (v0[] > (0.04 * v1[]))
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= !(v17[])
        return v2,v3,v18,v17,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 45
# arguments: #active#792 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#752_prev#793 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#792_use_dense#834 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#794_alt#842 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#752 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#784 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#757 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#754 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#794 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#768 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#771 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#770 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#751 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#792_alt#831 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#752_prev#793, ##active#792_alt#831, ##active#792_use_dense#834, ##active#794_alt#842, #D_bucket#752, #D_prev#784, #G_H#757, #G_L#754, #active#792, #active#794, #bucket#768, #delta#750, #hi#771, #lo#770, #start#751, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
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
    Finch.@finch_kernel function kernel_107ef78e5caf4540bf1158b166150041(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15 .= Inf
        for v28 = 1:v16
            let v29 = v0[v28]
                if !isequal(v29,Inf)
                    v15[v28] <<Finch.initwrite(Inf)>>= v29
                end
            end
        end
        return v1,v15,v2,v3,v4,v5,v6,v7,v0,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 46
# arguments: ##D_bucket#752_prev#791 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#752 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#752_prev#793 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#792_use_dense#834 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#794_alt#842 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#784 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#757 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#754 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#792 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#794 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#768 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#771 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#770 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#751 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#792_alt#831 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#752_prev#793, ##active#792_alt#831, ##active#792_use_dense#834, ##active#794_alt#842, #D_bucket#752, #D_prev#784, #G_H#757, #G_L#754, #active#792, #active#794, #bucket#768, #delta#750, #hi#771, #lo#770, #start#751, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = 1
    Finch.@finch_kernel function kernel_31569fd2454b41e283d97353c9852c07(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16 .= Inf
        for v30 = 1:v17
            let v31 = v1[v30]
                let v32 = v0[v30]
                    if !isequal(ifelse(!isequal(v32,v31),v31,Inf),Inf)
                        v16[v30] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v32,v31),v31,Inf)
                    end
                end
            end
        end
        return v2,v16,v3,v4,v1,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 47
# arguments: ##active#792_use_dense#834 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#752 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#752_prev#793 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#792_alt#831 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#794_alt#842 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#784 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#757 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#754 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#792 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#794 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#768 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#771 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#770 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#751 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#792_in_dense#833 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#752_prev#791 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#752_prev#791, ##D_bucket#752_prev#793, ##active#792_alt#831, ##active#792_in_dense#833, ##active#792_use_dense#834, ##active#794_alt#842, #D_bucket#752, #D_prev#784, #G_H#757, #G_L#754, #active#792, #active#794, #bucket#768, #delta#750, #hi#771, #lo#770, #start#751, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v18 = 1
    Finch.@finch_kernel function kernel_11f9385b41844d1f91ebd60861458963(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= v0[]
        v17 .= Inf
        for v31 = 1:v18
            v17[v31] <<Finch.initwrite(Inf)>>= v1[v31]
        end
        return v17,v2,v3,v16,v0,v4,v1,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 48
# arguments: #active#792 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#754 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#752_prev#791 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#752_prev#793 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#792_alt#831 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#792_in_dense#833 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#794_alt#842 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#752 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#784 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#757 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#794 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#768 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#771 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#770 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#751 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#772 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#752_prev#791, ##D_bucket#752_prev#793, ##active#792_alt#831, ##active#792_in_dense#833, ##active#794_alt#842, #D_bucket#752, #D_prev#784, #D_reached#772, #G_H#757, #G_L#754, #active#792, #active#794, #bucket#768, #delta#750, #hi#771, #lo#770, #start#751, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_e4e6578c05f449a5ace364b7d14086cc(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v20)
        v17 .= Inf
        for v32 = 1:v18
            let v33 = v0[v32]
                if !isequal(v33,Inf)
                    for v34 = 1:v20
                        let v35 = v1[v34,v32]
                            if !isequal((v33 + v35),Inf)
                                v17[v34] <<min>>= (v33 + v35)
                            end
                        end
                    end
                end
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v17,v9,v1,v0,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 49
# arguments: ##active#792_alt#831 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_L#754 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#752_prev#791 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#752_prev#793 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#792_in_dense#833 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#794_alt#842 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#752 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#784 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#757 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#792 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#794 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#768 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#771 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#770 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#751 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#772 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#752_prev#791, ##D_bucket#752_prev#793, ##active#792_alt#831, ##active#792_in_dense#833, ##active#794_alt#842, #D_bucket#752, #D_prev#784, #D_reached#772, #G_H#757, #G_L#754, #active#792, #active#794, #bucket#768, #delta#750, #hi#771, #lo#770, #start#751, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_f63e85418405417980b60fa1611dbe2f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v20)
        v17 .= Inf
        for v32 = 1:v18
            let v33 = v0[v32]
                if !isequal(v33,Inf)
                    for v34 = 1:v20
                        let v35 = v1[v34,v32]
                            if !isequal((v33 + v35),Inf)
                                v17[v34] <<min>>= (v33 + v35)
                            end
                        end
                    end
                end
            end
        end
        return v2,v3,v0,v4,v5,v6,v7,v17,v8,v1,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 50
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#772 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#784 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#752_prev#791 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#752_prev#793 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#792_alt#831 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#792_in_dense#833 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#794_alt#842 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#752 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#757 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#754 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#792 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#794 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#768 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#771 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#770 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#751 :: FiberTensorFType(ElementLevelFType(fv=inf)), #changed#783 :: FiberTensorFType(ElementLevelFType(fv=False)), ##changed#783_local#2909 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##D_bucket#752_prev#791, ##D_bucket#752_prev#793, ##active#792_alt#831, ##active#792_in_dense#833, ##active#794_alt#842, #D_bucket#752, #G_H#757, #G_L#754, #active#792, #active#794, #bucket#768, #changed#783, #delta#750, #hi#771, #lo#770, #start#751, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = Finch.Scalar{false, Bool}(false)
        v20 = 1
    Finch.@finch_kernel function kernel_87871616c8bf453cb4c527479fc196db(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        for v34 = 1:v20
            v0[v34] <<min>>= v1[v34]
        end
        v19 .= false
        for v35 = 1:v20
            v19[] |= !isequal(v0[v35],v2[v35])
        end
        v18 .= false
        v18[] := v19[]
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v18,v14,v15,v16,v17,v0
    end
end)

# block kernel 51
# arguments: ##active#792_in_dense#833 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#752_prev#793 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#792_alt#831 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#794_alt#842 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#752 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#757 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#754 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#792 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#794 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#768 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#751 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#792_in_alt#841 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#752_prev#793, ##active#792_alt#831, ##active#792_in_alt#841, ##active#794_alt#842, #D_bucket#752, #G_H#757, #G_L#754, #active#792, #active#794, #bucket#768, #delta#750, #start#751, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_b28ae104134e4cde90a8a7e3f62d4108(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v2,v13,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 52
# arguments: ##active#792_alt#831 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#752_prev#793 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#794_alt#842 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#752 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#757 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#754 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#794 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#768 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#751 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#792 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#792_nnz_count#822 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#792_nnz_count#822_local#2950 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##D_bucket#752_prev#793, ##active#792_alt#831, ##active#794_alt#842, #D_bucket#752, #G_H#757, #G_L#754, #active#792, #active#794, #bucket#768, #delta#750, #start#751, D, ##active#792_nnz_count#822
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = 1
    Finch.@finch_kernel function kernel_da6c589b3b974ea9830b81e40cc2cae2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v11 .= Inf
        v13 .= 0
        for v25 = 1:v14
            let v26 = v0[v25]
                v11[v25] <<Finch.initwrite(Inf)>>= v26
                v13[] += !isequal(v26,Inf)
            end
        end
        v12 .= 0
        v12[] := v13[]
        return v1,v0,v2,v3,v4,v5,v11,v6,v7,v8,v9,v10,v12
    end
end)

# block kernel 53
# arguments: ##D_bucket#752_stored#848 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#794_size#847 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_bucket#752_prev#793 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#792_alt#831 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#794_alt#842 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#752 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#757 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#754 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#792 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#794 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#768 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#751 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#794_est#849 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#794_use_dense#846 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#752_prev#793, ##active#792_alt#831, ##active#794_alt#842, ##active#794_use_dense#846, #D_bucket#752, #G_H#757, #G_L#754, #active#792, #active#794, #bucket#768, #delta#750, #start#751, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_aff1bb0cf89a438f8b1cb1ddbbed35e9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14[] := min(v0[],v1[])
        v15[] := (v14[] > (0.04 * v1[]))
        return v2,v3,v4,v15,v5,v6,v7,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 54
# arguments: ##D_bucket#752_prev#793 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#752 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#792_alt#831 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#794_alt#842 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#757 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#754 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#792 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#768 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#751 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#794 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#794_nnz_count#845 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#794_nnz_count#845_local#3034 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##active#792_alt#831, ##active#794_alt#842, #D_bucket#752, #G_H#757, #G_L#754, #active#792, #active#794, #bucket#768, #delta#750, #start#751, D, ##active#794_nnz_count#845
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = 1
    Finch.@finch_kernel function kernel_0415df7a85254ef4b6569c9652c8d2f6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v11 .= Inf
        v13 .= 0
        for v25 = 1:v14
            let v26 = v1[v25]
                let v27 = v0[v25]
                    v11[v25] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v27,v26),v26,Inf)
                    v13[] += !isequal(ifelse(!isequal(v27,v26),v26,Inf),Inf)
                end
            end
        end
        v12 .= 0
        v12[] := v13[]
        return v2,v3,v1,v4,v5,v6,v11,v7,v8,v9,v10,v12
    end
end)

# block kernel 55
# arguments: ##active#794_stored#850 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#794_size#851 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#792_alt#831 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#794_alt#842 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#752 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#757 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#754 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#792 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#794 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#768 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#751 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#794_use_dense#846 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#794_to_sparse#852 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#792_alt#831, ##active#794_alt#842, ##active#794_to_sparse#852, ##active#794_use_dense#846, #D_bucket#752, #G_H#757, #G_L#754, #active#792, #active#794, #bucket#768, #delta#750, #start#751, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_164acc156c184a2dbc8378dd56eb3575(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v13[] := (v0[] > (0.04 * v1[]))
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= !(v13[])
        return v2,v3,v14,v13,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 56
# arguments: #active#794 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#792_alt#831 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#794_use_dense#846 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#752 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#757 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#754 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#792 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#768 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#751 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#794_alt#842 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##active#792_alt#831, ##active#794_alt#842, ##active#794_use_dense#846, #D_bucket#752, #G_H#757, #G_L#754, #active#792, #active#794, #bucket#768, #delta#750, #start#751, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = 1
    Finch.@finch_kernel function kernel_b5c30ac8ca1a4b808794362b242a7223(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11 .= Inf
        for v22 = 1:v12
            let v23 = v0[v22]
                if !isequal(v23,Inf)
                    v11[v22] <<Finch.initwrite(Inf)>>= v23
                end
            end
        end
        return v1,v11,v2,v3,v4,v5,v6,v0,v7,v8,v9,v10
    end
end)

# block kernel 57
# arguments: ##D_bucket#752_prev#793 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#752 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#792_alt#831 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#794_use_dense#846 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#757 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#754 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#792 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#794 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#768 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#751 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#794_alt#842 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##active#792_alt#831, ##active#794_alt#842, ##active#794_use_dense#846, #D_bucket#752, #G_H#757, #G_L#754, #active#792, #active#794, #bucket#768, #delta#750, #start#751, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = 1
    Finch.@finch_kernel function kernel_a638d9bee5984e679b1b15410c2f2e5f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12 .= Inf
        for v24 = 1:v13
            let v25 = v1[v24]
                let v26 = v0[v24]
                    if !isequal(ifelse(!isequal(v26,v25),v25,Inf),Inf)
                        v12[v24] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v26,v25),v25,Inf)
                    end
                end
            end
        end
        return v2,v12,v3,v1,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 58
# arguments: ##active#794_use_dense#846 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#752 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#792_alt#831 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#794_alt#842 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#757 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#754 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#792 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#794 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#768 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#751 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#794_in_dense#844 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#752_prev#793 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#752_prev#793, ##active#792_alt#831, ##active#794_alt#842, ##active#794_in_dense#844, ##active#794_use_dense#846, #D_bucket#752, #G_H#757, #G_L#754, #active#792, #active#794, #bucket#768, #delta#750, #start#751, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = 1
    Finch.@finch_kernel function kernel_5dcd6d07ad9647f28b82aee671892e9f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= v0[]
        v13 .= Inf
        for v25 = 1:v14
            v13[v25] <<Finch.initwrite(Inf)>>= v1[v25]
        end
        return v13,v2,v3,v12,v0,v1,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 59
# arguments: #active#794 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#757 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#752_prev#793 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#792_alt#831 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#794_alt#842 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#794_in_dense#844 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#752 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#754 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#792 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#768 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#751 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached_heavy#774 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#752_prev#793, ##active#792_alt#831, ##active#794_alt#842, ##active#794_in_dense#844, #D_bucket#752, #D_reached_heavy#774, #G_H#757, #G_L#754, #active#792, #active#794, #bucket#768, #delta#750, #start#751, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_4d8d4a3d6cd94f8e9e5f435cc2be5a8f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16)
        v13 .= Inf
        for v26 = 1:v14
            let v27 = v0[v26]
                if !isequal(v27,Inf)
                    for v28 = 1:v16
                        let v29 = v1[v28,v26]
                            if !isequal((v27 + v29),Inf)
                                v13[v28] <<min>>= (v27 + v29)
                            end
                        end
                    end
                end
            end
        end
        return v2,v3,v4,v5,v6,v13,v1,v7,v8,v0,v9,v10,v11,v12
    end
end)

# block kernel 60
# arguments: ##active#794_alt#842 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#757 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#752_prev#793 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#792_alt#831 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#794_in_dense#844 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#752 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#754 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#792 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#794 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#768 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#751 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached_heavy#774 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#752_prev#793, ##active#792_alt#831, ##active#794_alt#842, ##active#794_in_dense#844, #D_bucket#752, #D_reached_heavy#774, #G_H#757, #G_L#754, #active#792, #active#794, #bucket#768, #delta#750, #start#751, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_b5df12e2d79a4bb5a1f28adac4fc5049(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16)
        v13 .= Inf
        for v26 = 1:v14
            let v27 = v0[v26]
                if !isequal(v27,Inf)
                    for v28 = 1:v16
                        let v29 = v1[v28,v26]
                            if !isequal((v27 + v29),Inf)
                                v13[v28] <<min>>= (v27 + v29)
                            end
                        end
                    end
                end
            end
        end
        return v2,v3,v0,v4,v5,v13,v1,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 61
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached_heavy#774 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #bucket#768 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#751 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#752_prev#793 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#792_alt#831 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#794_alt#842 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#794_in_dense#844 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#752 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#757 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#754 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#792 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#794 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #remaining#769 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#776 :: FiberTensorFType(ElementLevelFType(fv=False)), ##bucket#768_local#3320 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64), ##start#751_local#3323 :: LocalScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64), ##delta#750_local#3326 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##remaining#769_local#3329 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##D_bucket#752_prev#793, ##active#792_alt#831, ##active#794_alt#842, ##active#794_in_dense#844, #D_bucket#752, #G_H#757, #G_L#754, #active#792, #active#794, #bucket#768, #condition#776, #delta#750, #start#751, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Scalar{0, Int64}(0)
        v17 = Finch.Scalar{Inf, Float64}(Inf)
        v18 = Finch.Scalar{0.0, Float64}(0.0)
        v19 = Finch.Scalar{0, Int64}(0)
        v20 = 1
    Finch.@finch_kernel function kernel_35179028ca384bccb9804138f1a359c1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v16 .= 0
        v16[] := v2[]
        v17 .= Inf
        v17[] := v3[]
        v18 .= 0.0
        v18[] := v4[]
        for v32 = 1:v20
            v0[v32] <<min>>= v1[v32]
        end
        v16[] += 1
        v19 .= 0
        for v33 = 1:v20
            let v34 = v0[v33]
                v19[] += Finch.and((v34 >= (v17[] + (v16[] * v18[]))),!isequal(v34,Inf))
            end
        end
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= (v19[] > 0)
        v2 .= 0
        v2[] := v16[]
        return v5,v6,v7,v8,v9,v10,v11,v12,v13,v2,v15,v4,v3,v0
    end
end)

# block kernel 62
# arguments: ##active#794_in_dense#844 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#794_in_alt#853 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#794_in_alt#853, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_b608bb1249da47abbfd470968d89d3db(v0,v1,v2)
        v2 .= false
        v2[] <<Finch.initwrite(false)>>= !(v0[])
        return v2,v1
    end
end)

# block kernel 63
# arguments: #init_arg#788 :: FiberTensorFType(ElementLevelFType(fv=0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#786 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #changed#786, #init_arg#788, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_6c56e4a58c1c4ac8a91805d531663d86(v0,v1,v2,v3)
        v3[] := true
        return v3,v0,v1,v2
    end
end)

# block kernel 64
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #init_arg#788 :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#795 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: #D_prev#795, #init_arg#788, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = 1
    Finch.@finch_kernel function kernel_e58a0225789f45ab916086be8522132b(v0,v1,v2,v3,v4)
        v3 .= Inf
        for v8 = 1:v4
            v3[v8] <<Finch.initwrite(Inf)>>= v0[v8]
        end
        return v3,v1,v0,v2
    end
end)

# block kernel 65
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#795 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #changed#786 :: FiberTensorFType(ElementLevelFType(fv=False)), ##changed#786_local#3378 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: #D_prev#795, #active#796, #changed#786, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = 1
    Finch.@finch_kernel function kernel_156228e4f0f544bdae1794791e979499(v0,v1,v2,v3,v4,v5,v6,v7)
        v4 .= Inf
        for v13 = 1:v7
            let v14 = v0[v13]
                if !isequal(v14,Inf)
                    for v15 = 1:v7
                        v4[v15] <<min>>= (v14 + v1[v15,v13])
                    end
                end
            end
        end
        for v16 = 1:v7
            v0[v16] <<min>>= v4[v16]
        end
        v6 .= false
        for v17 = 1:v7
            v6[] |= !isequal(v0[v17],v2[v17])
        end
        v5 .= false
        v5[] := v6[]
        return v2,v3,v5,v0,v1
    end
end)

# block kernel 66
# arguments: ##active#796_alt#854 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#795 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #changed#786 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#796_in_dense#856 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#796_alt#854, ##active#796_in_dense#856, #D_prev#795, #active#796, #changed#786, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_5976397d822b45ae8da0b588d0786855(v0,v1,v2,v3,v4,v5,v6)
        v6[] := true
        return v0,v6,v1,v2,v3,v4,v5
    end
end)

# block kernel 67
# arguments: #D_stored#860 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#796_size#859 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#796_alt#854 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#795 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#796_est#861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#796_use_dense#858 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#796_alt#854, ##active#796_use_dense#858, #D_prev#795, #active#796, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_bdba41301e354d1eb169ec61c62daaa4(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v7[] := min(v0[],v1[])
        v8[] := (v7[] > (0.04 * v1[]))
        return v2,v8,v3,v4,v5,v6
    end
end)

# block kernel 68
# arguments: #D_prev#795 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#796_alt#854 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#796_nnz_count#857 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#796_nnz_count#857_local#3451 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##active#796_alt#854, #active#796, D, G, ##active#796_nnz_count#857
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Scalar{0, Int64}(0)
        v7 = 1
    Finch.@finch_kernel function kernel_223de9babec34e058dc311dbdc9ef469(v0,v1,v2,v3,v4,v5,v6,v7)
        v4 .= Inf
        v6 .= 0
        for v13 = 1:v7
            let v14 = v1[v13]
                let v15 = v0[v13]
                    v4[v13] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v15,v14),v14,Inf)
                    v6[] += !isequal(ifelse(!isequal(v15,v14),v14,Inf),Inf)
                end
            end
        end
        v5 .= 0
        v5[] := v6[]
        return v2,v4,v1,v3,v5
    end
end)

# block kernel 69
# arguments: ##active#796_stored#862 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#796_size#863 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#796_alt#854 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #active#796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#796_use_dense#858 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#796_to_sparse#864 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#796_alt#854, ##active#796_to_sparse#864, ##active#796_use_dense#858, #active#796, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_1e179d71c4db4ba69cbff221a75e17a9(v0,v1,v2,v3,v4,v5,v6,v7)
        v6[] := (v0[] > (0.04 * v1[]))
        v7 .= false
        v7[] <<Finch.initwrite(false)>>= !(v6[])
        return v2,v7,v6,v3,v4,v5
    end
end)

# block kernel 70
# arguments: #active#796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#796_use_dense#858 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#796_alt#854 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##active#796_alt#854, ##active#796_use_dense#858, #active#796, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = 1
    Finch.@finch_kernel function kernel_788a86fc86c74cc9ab730ffd77fe705f(v0,v1,v2,v3,v4,v5)
        v4 .= Inf
        for v10 = 1:v5
            let v11 = v0[v10]
                if !isequal(v11,Inf)
                    v4[v10] <<Finch.initwrite(Inf)>>= v11
                end
            end
        end
        return v4,v1,v0,v2,v3
    end
end)

# block kernel 71
# arguments: #D_prev#795 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#796_use_dense#858 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#796_alt#854 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##active#796_alt#854, ##active#796_use_dense#858, #active#796, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = 1
    Finch.@finch_kernel function kernel_30d2217a51d847bd9e51acdd8a9e11fc(v0,v1,v2,v3,v4,v5,v6)
        v5 .= Inf
        for v12 = 1:v6
            let v13 = v1[v12]
                let v14 = v0[v12]
                    if !isequal(ifelse(!isequal(v14,v13),v13,Inf),Inf)
                        v5[v12] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v14,v13),v13,Inf)
                    end
                end
            end
        end
        return v5,v2,v3,v1,v4
    end
end)

# block kernel 72
# arguments: ##active#796_use_dense#858 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#796_alt#854 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #active#796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#796_in_dense#856 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#795 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##active#796_alt#854, ##active#796_in_dense#856, ##active#796_use_dense#858, #D_prev#795, #active#796, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = 1
    Finch.@finch_kernel function kernel_46a0443cd87544048dae16090a582dbf(v0,v1,v2,v3,v4,v5,v6,v7)
        v5 .= false
        v5[] <<Finch.initwrite(false)>>= v0[]
        v6 .= Inf
        for v13 = 1:v7
            v6[v13] <<Finch.initwrite(Inf)>>= v1[v13]
        end
        return v2,v5,v0,v6,v3,v1,v4
    end
end)

# block kernel 73
# arguments: #active#796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#796_alt#854 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#796_in_dense#856 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#795 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##active#796_alt#854, ##active#796_in_dense#856, #D_prev#795, #active#796, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = 1
        v9 = 1
    Finch.@finch_kernel function kernel_a4a6cef3051346f0996a19404e1cecc6(v0,v1,v2,v3,v4,v5,v6,v7,v9)
        v6 .= Inf
        for v14 = 1:v7
            let v15 = v0[v14]
                if !isequal(v15,Inf)
                    for v16 = 1:v9
                        v6[v16] <<min>>= (v15 + v1[v16,v14])
                    end
                end
            end
        end
        return v2,v3,v4,v0,v5,v6,v1
    end
end)

# block kernel 74
# arguments: ##active#796_alt#854 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#796_in_dense#856 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#795 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##active#796_alt#854, ##active#796_in_dense#856, #D_prev#795, #active#796, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = 1
        v9 = 1
    Finch.@finch_kernel function kernel_af2e98ceb37b48509d10dd6d7b1a2203(v0,v1,v2,v3,v4,v5,v6,v7,v9)
        v6 .= Inf
        for v14 = 1:v7
            let v15 = v0[v14]
                if !isequal(v15,Inf)
                    for v16 = 1:v9
                        v6[v16] <<min>>= (v15 + v1[v16,v14])
                    end
                end
            end
        end
        return v0,v2,v3,v4,v5,v6,v1
    end
end)

# block kernel 75
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#795 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#796_alt#854 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#796_in_dense#856 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#786 :: FiberTensorFType(ElementLevelFType(fv=False)), ##changed#786_local#3602 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##active#796_alt#854, ##active#796_in_dense#856, #D_prev#795, #active#796, #changed#786, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Scalar{false, Bool}(false)
        v9 = 1
    Finch.@finch_kernel function kernel_ec2c92dd83f849b081cacfe7bf24d1e1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        for v16 = 1:v9
            v0[v16] <<min>>= v1[v16]
        end
        v8 .= false
        for v17 = 1:v9
            v8[] |= !isequal(v0[v17],v2[v17])
        end
        v7 .= false
        v7[] := v8[]
        return v3,v4,v2,v5,v7,v0,v6
    end
end)

# block kernel 76
# arguments: ##active#796_in_dense#856 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#796_in_alt#865 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#796_in_alt#865, D
# reuses kernel_b608bb1249da47abbfd470968d89d3db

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
    local nG0, D, _ok_778, _condition_779, __ok_778_local_881, _delta_750, _start_751, __start_751_local_896, _init_arg_753, _D_bucket_752, _ok_760, _condition_777, __delta_750_local_919, __ok_760_local_922, _bucket_761, _remaining_762, _condition_767, _init_arg_797, _active_790, __active_790_nnz_count_810, _init_arg_808, __active_790_alt_807, _lo_763, _hi_764, _changed_780, _D_prev_781, _D_reached_765, __active_790_in_dense_809, __lo_763_local_1047, __hi_764_local_1050, __changed_780_local_1053, __D_bucket_752_prev_789, __lo_763_local_1126, __hi_764_local_1129, __active_790_size_812, __D_bucket_752_stored_813, __active_790_est_814, __active_790_use_dense_811, ___active_790_nnz_count_810_local_1230, __active_790_stored_815, __active_790_size_816, __active_790_to_sparse_817, __changed_780_local_1484, __active_790_in_alt_818, ___active_790_nnz_count_810_local_1509, __bucket_761_local_1080, __start_751_local_1083, __delta_750_local_1086, __remaining_762_local_1089, _G_L_754, _G_H_757, _bucket_768, _remaining_769, _condition_776, __delta_750_local_977, _lo_770, _hi_771, _changed_783, _D_prev_784, __lo_770_local_1567, __hi_771_local_1570, _init_arg_801, __D_bucket_752_prev_791, _active_792, __active_792_nnz_count_822, _D_reached_772, __changed_783_local_1648, _init_arg_820, __active_792_alt_819, __active_792_in_dense_821, __lo_770_local_1726, __hi_771_local_1729, __active_792_size_824, __D_bucket_752_stored_825, __active_792_est_826, __active_792_use_dense_823, ___active_792_nnz_count_822_local_1839, __active_792_stored_827, __active_792_size_828, __active_792_to_sparse_829, __changed_783_local_2130, __active_792_in_alt_830, _init_arg_803, __D_bucket_752_prev_793, _active_794, __active_794_nnz_count_845, _D_reached_heavy_774, __bucket_768_local_2198, __start_751_local_2201, __delta_750_local_2204, __remaining_769_local_2207, _init_arg_843, __active_794_alt_842, __active_794_in_dense_844, _init_arg_832, __active_792_alt_831, __active_792_in_dense_833, __lo_770_local_2353, __hi_771_local_2356, __changed_783_local_2359, __lo_770_local_2409, __hi_771_local_2412, __active_792_size_835, __D_bucket_752_stored_836, __active_792_est_837, __active_792_use_dense_834, ___active_792_nnz_count_822_local_2555, __active_792_stored_838, __active_792_size_839, __active_792_to_sparse_840, __changed_783_local_2909, __active_792_in_alt_841, ___active_792_nnz_count_822_local_2950, __active_794_size_847, __D_bucket_752_stored_848, __active_794_est_849, __active_794_use_dense_846, ___active_794_nnz_count_845_local_3034, __active_794_stored_850, __active_794_size_851, __active_794_to_sparse_852, __bucket_768_local_3320, __start_751_local_3323, __delta_750_local_3326, __remaining_769_local_3329, __active_794_in_alt_853, _init_arg_788, _changed_786, _D_prev_795, _active_796, __active_796_nnz_count_857, D_new, __changed_786_local_3378, _init_arg_855, __active_796_alt_854, __active_796_in_dense_856, __active_796_size_859, _D_stored_860, __active_796_est_861, __active_796_use_dense_858, ___active_796_nnz_count_857_local_3451, __active_796_stored_862, __active_796_size_863, __active_796_to_sparse_864, __changed_786_local_3602, __active_796_in_alt_865
    glam_args = (G, source, )
    nG0 = glam_size(G, 0)
    D = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(nG0[]))), Int(nG0[])))
    nG0 = glam_release!(nG0, glam_args)
    _ok_778 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _condition_779 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    __ok_778_local_881 = Finch.Scalar{true, Bool}(true)
    (_condition_779, D, G, ) = kernel_2122e08e02be48d8a7d6c55adef61351(D, source, G, _ok_778, _condition_779, __ok_778_local_881, finch_size(G, 0), finch_size(G, 1))
    __ok_778_local_881 = glam_release!(__ok_778_local_881, glam_args)
    _ok_778 = glam_release!(_ok_778, glam_args)
    if _condition_779[]
        _condition_779 = glam_release!(_condition_779, glam_args)
        _delta_750 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        _start_751 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        __start_751_local_896 = Finch.Scalar{Inf, Float64}(Inf)
        (_delta_750, _start_751, D, G, ) = kernel_c1462b659e184b7b8bed30376a4d8875(D, G, _delta_750, _start_751, __start_751_local_896, finch_size(D, 0))
        __start_751_local_896 = glam_release!(__start_751_local_896, glam_args)
        _init_arg_753 = glam_size(D, 0)
        _D_bucket_752 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_753[]))), Int(_init_arg_753[])))
        _init_arg_753 = glam_release!(_init_arg_753, glam_args)
        _ok_760 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        _condition_777 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        __delta_750_local_919 = Finch.Scalar{0.0, Float64}(0.0)
        __ok_760_local_922 = Finch.Scalar{true, Bool}(true)
        (_D_bucket_752, _condition_777, _delta_750, _start_751, D, G, ) = kernel_ba3ba0a0764a4037b6d8bdaa4790a1f8(G, _delta_750, _D_bucket_752, _start_751, D, _ok_760, _condition_777, __delta_750_local_919, __ok_760_local_922, finch_size(G, 0), finch_size(G, 1))
        __delta_750_local_919 = glam_release!(__delta_750_local_919, glam_args)
        __ok_760_local_922 = glam_release!(__ok_760_local_922, glam_args)
        _ok_760 = glam_release!(_ok_760, glam_args)
        if _condition_777[]
            _condition_777 = glam_release!(_condition_777, glam_args)
            _bucket_761 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _remaining_762 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _condition_767 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (_D_bucket_752, _bucket_761, _condition_767, _delta_750, _start_751, D, G, ) = kernel_520f639537b7443b900c036cfd774797(_D_bucket_752, _delta_750, _start_751, D, G, _bucket_761, _remaining_762, _condition_767)
            _remaining_762 = glam_release!(_remaining_762, glam_args)
            _init_arg_797 = glam_size(_D_bucket_752, 0)
            _D_bucket_752 = glam_release!(_D_bucket_752, glam_args)
            _active_790 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_797[]))), Int(_init_arg_797[])))
            _init_arg_797 = glam_release!(_init_arg_797, glam_args)
            __active_790_nnz_count_810 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
            __active_790_nnz_count_810 = glam_release!(__active_790_nnz_count_810, glam_args)
            _init_arg_808 = glam_size(_active_790, 0)
            __active_790_alt_807 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_808[]))), Int(_init_arg_808[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_808[])), Finch.PlusOneVector(Int64[])))
            _init_arg_808 = glam_release!(_init_arg_808, glam_args)
            while _condition_767[]
                _condition_767 = glam_release!(_condition_767, glam_args)
                _lo_763 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _hi_764 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _changed_780 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__active_790_alt_807, _active_790, _bucket_761, _changed_780, _delta_750, _hi_764, _lo_763, _start_751, D, G, ) = kernel_4451c4fae7184a268b14fc46345b529e(_start_751, _bucket_761, _delta_750, __active_790_alt_807, _active_790, D, G, _lo_763, _hi_764, _changed_780)
                while _changed_780[]
                    _changed_780 = glam_release!(_changed_780, glam_args)
                    _D_prev_781 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                    _D_bucket_752 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                    _D_reached_765 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), ))
                    _changed_780 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __active_790_in_dense_809 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __lo_763_local_1047 = Finch.Scalar{0.0, Float64}(0.0)
                    __hi_764_local_1050 = Finch.Scalar{0.0, Float64}(0.0)
                    __changed_780_local_1053 = Finch.Scalar{false, Bool}(false)
                    (__D_bucket_752_prev_789, __active_790_alt_807, __active_790_in_dense_809, _active_790, _bucket_761, _changed_780, _delta_750, _hi_764, _lo_763, _start_751, D, G, ) = kernel_72fc2eaf05ac4316b6199bee4a199b83(D, _lo_763, _hi_764, G, __active_790_alt_807, _active_790, _bucket_761, _delta_750, _start_751, _D_prev_781, _D_bucket_752, _D_reached_765, _changed_780, __active_790_in_dense_809, __lo_763_local_1047, __hi_764_local_1050, __changed_780_local_1053, finch_size(D, 0))
                    __changed_780_local_1053 = glam_release!(__changed_780_local_1053, glam_args)
                    __hi_764_local_1050 = glam_release!(__hi_764_local_1050, glam_args)
                    __lo_763_local_1047 = glam_release!(__lo_763_local_1047, glam_args)
                    _D_prev_781 = glam_release!(_D_prev_781, glam_args)
                    _D_reached_765 = glam_release!(_D_reached_765, glam_args)
                    while _changed_780[]
                        _changed_780 = glam_release!(_changed_780, glam_args)
                        _D_prev_781 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                        _D_bucket_752 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                        __lo_763_local_1126 = Finch.Scalar{0.0, Float64}(0.0)
                        __hi_764_local_1129 = Finch.Scalar{0.0, Float64}(0.0)
                        (__D_bucket_752_prev_789, __active_790_alt_807, _D_bucket_752, _D_prev_781, _active_790, _bucket_761, _delta_750, _hi_764, _lo_763, _start_751, D, G, ) = kernel_42199908fc2e48ee8f3af66fc29cac9b(D, _lo_763, _hi_764, __D_bucket_752_prev_789, __active_790_alt_807, _active_790, _bucket_761, _delta_750, _start_751, G, _D_prev_781, _D_bucket_752, __lo_763_local_1126, __hi_764_local_1129, finch_size(D, 0))
                        __active_790_in_dense_809 = glam_release!(__active_790_in_dense_809, glam_args)
                        __hi_764_local_1129 = glam_release!(__hi_764_local_1129, glam_args)
                        __lo_763_local_1126 = glam_release!(__lo_763_local_1126, glam_args)
                        __active_790_size_812 = glam_size(_active_790, 0)
                        __D_bucket_752_stored_813 = glam_dimension_size(_D_bucket_752, 0)
                        __active_790_est_814 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __active_790_use_dense_811 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__D_bucket_752_prev_789, __active_790_alt_807, __active_790_use_dense_811, _D_bucket_752, _D_prev_781, _active_790, _bucket_761, _delta_750, _hi_764, _lo_763, _start_751, D, G, ) = kernel_92038328790d433991758a2f597fbbbb(__D_bucket_752_stored_813, __active_790_size_812, __D_bucket_752_prev_789, __active_790_alt_807, _D_bucket_752, _D_prev_781, _active_790, _bucket_761, _delta_750, _hi_764, _lo_763, _start_751, D, G, __active_790_est_814, __active_790_use_dense_811)
                        __D_bucket_752_stored_813 = glam_release!(__D_bucket_752_stored_813, glam_args)
                        __active_790_est_814 = glam_release!(__active_790_est_814, glam_args)
                        __active_790_size_812 = glam_release!(__active_790_size_812, glam_args)
                        if __active_790_use_dense_811[]
                            _active_790 = glam_release!(_active_790, glam_args)
                            _active_790 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__D_bucket_752_prev_789, 0), ))
                            __active_790_nnz_count_810 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                            ___active_790_nnz_count_810_local_1230 = Finch.Scalar{0, Int64}(0)
                            (__active_790_alt_807, _D_bucket_752, _D_prev_781, _active_790, _bucket_761, _delta_750, _hi_764, _lo_763, _start_751, D, G, __active_790_nnz_count_810, ) = kernel_afe258d5f6824f1abbeff29299308ab9(__D_bucket_752_prev_789, _D_bucket_752, __active_790_alt_807, _D_prev_781, _bucket_761, _delta_750, _hi_764, _lo_763, _start_751, D, G, _active_790, __active_790_nnz_count_810, ___active_790_nnz_count_810_local_1230, finch_size(__D_bucket_752_prev_789, 0))
                            ___active_790_nnz_count_810_local_1230 = glam_release!(___active_790_nnz_count_810_local_1230, glam_args)
                            __D_bucket_752_prev_789 = glam_release!(__D_bucket_752_prev_789, glam_args)
                            __active_790_use_dense_811 = glam_release!(__active_790_use_dense_811, glam_args)
                            __active_790_stored_815 = glam_nnz(_active_790, __active_790_nnz_count_810, 0)
                            __active_790_nnz_count_810 = glam_release!(__active_790_nnz_count_810, glam_args)
                            __active_790_size_816 = glam_size(_active_790, 0)
                            __active_790_use_dense_811 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            __active_790_to_sparse_817 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            (__active_790_alt_807, __active_790_to_sparse_817, __active_790_use_dense_811, _D_bucket_752, _D_prev_781, _active_790, _bucket_761, _delta_750, _hi_764, _lo_763, _start_751, D, G, ) = kernel_84d188dcfc2f4399ae944b399c12ce4e(__active_790_stored_815, __active_790_size_816, __active_790_alt_807, _D_bucket_752, _D_prev_781, _active_790, _bucket_761, _delta_750, _hi_764, _lo_763, _start_751, D, G, __active_790_use_dense_811, __active_790_to_sparse_817)
                            __active_790_size_816 = glam_release!(__active_790_size_816, glam_args)
                            __active_790_stored_815 = glam_release!(__active_790_stored_815, glam_args)
                            if __active_790_to_sparse_817[]
                                __active_790_to_sparse_817 = glam_release!(__active_790_to_sparse_817, glam_args)
                                __active_790_alt_807 = glam_release!(__active_790_alt_807, glam_args)
                                __active_790_alt_807 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_790, 0), ))
                                (__active_790_alt_807, __active_790_use_dense_811, _D_bucket_752, _D_prev_781, _active_790, _bucket_761, _delta_750, _hi_764, _lo_763, _start_751, D, G, ) = kernel_e9e46725f03f4dc89c326c7fc21edf24(_active_790, __active_790_use_dense_811, _D_bucket_752, _D_prev_781, _bucket_761, _delta_750, _hi_764, _lo_763, _start_751, D, G, __active_790_alt_807, finch_size(_active_790, 0))
                            else
                                __active_790_to_sparse_817 = glam_release!(__active_790_to_sparse_817, glam_args)
                            end
                        else
                            __active_790_alt_807 = glam_release!(__active_790_alt_807, glam_args)
                            __active_790_alt_807 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_bucket_752_prev_789, 0), ))
                            (__active_790_alt_807, __active_790_use_dense_811, _D_bucket_752, _D_prev_781, _active_790, _bucket_761, _delta_750, _hi_764, _lo_763, _start_751, D, G, ) = kernel_69ad1983191e4d27a7b06f6761408087(__D_bucket_752_prev_789, _D_bucket_752, __active_790_use_dense_811, _D_prev_781, _active_790, _bucket_761, _delta_750, _hi_764, _lo_763, _start_751, D, G, __active_790_alt_807, finch_size(__D_bucket_752_prev_789, 0))
                            __D_bucket_752_prev_789 = glam_release!(__D_bucket_752_prev_789, glam_args)
                        end
                        __active_790_in_dense_809 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __D_bucket_752_prev_789 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_752, 0), ))
                        (__D_bucket_752_prev_789, __active_790_alt_807, __active_790_in_dense_809, __active_790_use_dense_811, _D_prev_781, _active_790, _bucket_761, _delta_750, _hi_764, _lo_763, _start_751, D, G, ) = kernel_6c350e2b9e2a44bf9aec6b348a9e4609(__active_790_use_dense_811, _D_bucket_752, __active_790_alt_807, _D_prev_781, _active_790, _bucket_761, _delta_750, _hi_764, _lo_763, _start_751, D, G, __active_790_in_dense_809, __D_bucket_752_prev_789, finch_size(_D_bucket_752, 0))
                        _D_bucket_752 = glam_release!(_D_bucket_752, glam_args)
                        if __active_790_use_dense_811[]
                            __active_790_use_dense_811 = glam_release!(__active_790_use_dense_811, glam_args)
                            _D_reached_765 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(G, 1), ))
                            (__D_bucket_752_prev_789, __active_790_alt_807, __active_790_in_dense_809, _D_prev_781, _D_reached_765, _active_790, _bucket_761, _delta_750, _hi_764, _lo_763, _start_751, D, G, ) = kernel_f7f32608267745c189249a63e8df1d58(_active_790, G, __D_bucket_752_prev_789, __active_790_alt_807, __active_790_in_dense_809, _D_prev_781, _bucket_761, _delta_750, _hi_764, _lo_763, _start_751, D, _D_reached_765, finch_size(_active_790, 0), finch_size(G, 1))
                        else
                            __active_790_use_dense_811 = glam_release!(__active_790_use_dense_811, glam_args)
                            _D_reached_765 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(G, 1), ))
                            (__D_bucket_752_prev_789, __active_790_alt_807, __active_790_in_dense_809, _D_prev_781, _D_reached_765, _active_790, _bucket_761, _delta_750, _hi_764, _lo_763, _start_751, D, G, ) = kernel_32bd66e2e75a40cdb11272f4a407d14c(__active_790_alt_807, G, __D_bucket_752_prev_789, __active_790_in_dense_809, _D_prev_781, _active_790, _bucket_761, _delta_750, _hi_764, _lo_763, _start_751, D, _D_reached_765, finch_size(__active_790_alt_807, 0), finch_size(G, 1))
                        end
                        _changed_780 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __changed_780_local_1484 = Finch.Scalar{false, Bool}(false)
                        (__D_bucket_752_prev_789, __active_790_alt_807, __active_790_in_dense_809, _active_790, _bucket_761, _changed_780, _delta_750, _hi_764, _lo_763, _start_751, D, G, ) = kernel_ffdb85e4eaa84290a16460fe7773d14e(D, _D_reached_765, _D_prev_781, __D_bucket_752_prev_789, __active_790_alt_807, __active_790_in_dense_809, _active_790, _bucket_761, _delta_750, _hi_764, _lo_763, _start_751, G, _changed_780, __changed_780_local_1484, finch_size(D, 0))
                        __changed_780_local_1484 = glam_release!(__changed_780_local_1484, glam_args)
                        _D_prev_781 = glam_release!(_D_prev_781, glam_args)
                        _D_reached_765 = glam_release!(_D_reached_765, glam_args)
                    end
                    _changed_780 = glam_release!(_changed_780, glam_args)
                    __active_790_in_alt_818 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__active_790_alt_807, __active_790_in_alt_818, _active_790, _bucket_761, _delta_750, _start_751, D, G, ) = kernel_7c67ce6472844a44aa0797c2923db91c(__active_790_in_dense_809, __active_790_alt_807, _active_790, _bucket_761, _delta_750, _start_751, D, G, __active_790_in_alt_818)
                    __D_bucket_752_prev_789 = glam_release!(__D_bucket_752_prev_789, glam_args)
                    __active_790_in_dense_809 = glam_release!(__active_790_in_dense_809, glam_args)
                    _hi_764 = glam_release!(_hi_764, glam_args)
                    _lo_763 = glam_release!(_lo_763, glam_args)
                    if __active_790_in_alt_818[]
                        __active_790_in_alt_818 = glam_release!(__active_790_in_alt_818, glam_args)
                        _active_790 = glam_release!(_active_790, glam_args)
                        _active_790 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__active_790_alt_807, 0), ))
                        __active_790_nnz_count_810 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        ___active_790_nnz_count_810_local_1509 = Finch.Scalar{0, Int64}(0)
                        (__active_790_alt_807, _active_790, _bucket_761, _delta_750, _start_751, D, G, __active_790_nnz_count_810, ) = kernel_7b69e856ca3747e0ad79776899f81765(__active_790_alt_807, _bucket_761, _delta_750, _start_751, D, G, _active_790, __active_790_nnz_count_810, ___active_790_nnz_count_810_local_1509, finch_size(__active_790_alt_807, 0))
                        ___active_790_nnz_count_810_local_1509 = glam_release!(___active_790_nnz_count_810_local_1509, glam_args)
                        __active_790_nnz_count_810 = glam_release!(__active_790_nnz_count_810, glam_args)
                    else
                        __active_790_in_alt_818 = glam_release!(__active_790_in_alt_818, glam_args)
                    end
                    break
                end
                _changed_780 = glam_release!(_changed_780, glam_args)
                _remaining_762 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                _condition_767 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                __bucket_761_local_1080 = Finch.Scalar{0, Int64}(0)
                __start_751_local_1083 = Finch.Scalar{Inf, Float64}(Inf)
                __delta_750_local_1086 = Finch.Scalar{0.0, Float64}(0.0)
                __remaining_762_local_1089 = Finch.Scalar{0, Int64}(0)
                (__active_790_alt_807, _active_790, _bucket_761, _condition_767, _delta_750, _start_751, D, G, ) = kernel_9be78cfc8fee4ef78550d00003c36338(_bucket_761, D, _start_751, _delta_750, __active_790_alt_807, _active_790, G, _remaining_762, _condition_767, __bucket_761_local_1080, __start_751_local_1083, __delta_750_local_1086, __remaining_762_local_1089, finch_size(D, 0))
                __bucket_761_local_1080 = glam_release!(__bucket_761_local_1080, glam_args)
                __delta_750_local_1086 = glam_release!(__delta_750_local_1086, glam_args)
                __remaining_762_local_1089 = glam_release!(__remaining_762_local_1089, glam_args)
                __start_751_local_1083 = glam_release!(__start_751_local_1083, glam_args)
                _hi_764 = glam_release!(_hi_764, glam_args)
                _lo_763 = glam_release!(_lo_763, glam_args)
                _remaining_762 = glam_release!(_remaining_762, glam_args)
            end
            _condition_767 = glam_release!(_condition_767, glam_args)
            __active_790_alt_807 = glam_release!(__active_790_alt_807, glam_args)
            _active_790 = glam_release!(_active_790, glam_args)
            _bucket_761 = glam_release!(_bucket_761, glam_args)
            _delta_750 = glam_release!(_delta_750, glam_args)
            _start_751 = glam_release!(_start_751, glam_args)
        else
            _condition_777 = glam_release!(_condition_777, glam_args)
            _G_L_754 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            _G_H_757 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            _bucket_768 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _remaining_769 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _condition_776 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            __delta_750_local_977 = Finch.Scalar{0.0, Float64}(0.0)
            (_D_bucket_752, _G_H_757, _G_L_754, _bucket_768, _condition_776, _delta_750, _start_751, D, ) = kernel_780222fe571c48f18eb25ee9eb44c6d0(_delta_750, G, _D_bucket_752, _start_751, D, _G_L_754, _G_H_757, _bucket_768, _remaining_769, _condition_776, __delta_750_local_977, finch_size(G, 0), finch_size(G, 1))
            __delta_750_local_977 = glam_release!(__delta_750_local_977, glam_args)
            _remaining_769 = glam_release!(_remaining_769, glam_args)
            while _condition_776[]
                _condition_776 = glam_release!(_condition_776, glam_args)
                _lo_770 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _hi_771 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _changed_783 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (_D_bucket_752, _G_H_757, _G_L_754, _bucket_768, _changed_783, _delta_750, _hi_771, _lo_770, _start_751, D, ) = kernel_dc78acb2ff084b7f9d0462c50c8004b2(_start_751, _bucket_768, _delta_750, _D_bucket_752, _G_H_757, _G_L_754, D, _lo_770, _hi_771, _changed_783)
                while _changed_783[]
                    _changed_783 = glam_release!(_changed_783, glam_args)
                    _D_bucket_752 = glam_release!(_D_bucket_752, glam_args)
                    _D_prev_784 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                    _D_bucket_752 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                    __lo_770_local_1567 = Finch.Scalar{0.0, Float64}(0.0)
                    __hi_771_local_1570 = Finch.Scalar{0.0, Float64}(0.0)
                    (_D_bucket_752, _D_prev_784, _G_H_757, _G_L_754, _bucket_768, _delta_750, _hi_771, _lo_770, _start_751, D, ) = kernel_821c93a7d67241928e7a20fcfa1aadca(D, _lo_770, _hi_771, _G_H_757, _G_L_754, _bucket_768, _delta_750, _start_751, _D_prev_784, _D_bucket_752, __lo_770_local_1567, __hi_771_local_1570, finch_size(D, 0))
                    __hi_771_local_1570 = glam_release!(__hi_771_local_1570, glam_args)
                    __lo_770_local_1567 = glam_release!(__lo_770_local_1567, glam_args)
                    _init_arg_801 = glam_size(_D_bucket_752, 0)
                    __D_bucket_752_prev_791 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_752, 0), ))
                    (__D_bucket_752_prev_791, _D_bucket_752, _D_prev_784, _G_H_757, _G_L_754, _bucket_768, _delta_750, _hi_771, _init_arg_801, _lo_770, _start_751, D, ) = kernel_d9f318a7f53d495f92cec3e6b16107e4(_D_bucket_752, _D_prev_784, _G_H_757, _G_L_754, _bucket_768, _delta_750, _hi_771, _init_arg_801, _lo_770, _start_751, D, __D_bucket_752_prev_791, finch_size(_D_bucket_752, 0))
                    _active_792 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_801[]))), Int(_init_arg_801[])))
                    _init_arg_801 = glam_release!(_init_arg_801, glam_args)
                    __active_792_nnz_count_822 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
                    __active_792_nnz_count_822 = glam_release!(__active_792_nnz_count_822, glam_args)
                    _D_reached_772 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_L_754, 1), ))
                    _changed_783 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __changed_783_local_1648 = Finch.Scalar{false, Bool}(false)
                    (__D_bucket_752_prev_791, _D_bucket_752, _G_H_757, _G_L_754, _active_792, _bucket_768, _changed_783, _delta_750, _hi_771, _lo_770, _start_751, D, ) = kernel_8b5d59fd7a9146e7835aab65d5cff69a(_D_bucket_752, _G_L_754, D, _D_prev_784, __D_bucket_752_prev_791, _G_H_757, _active_792, _bucket_768, _delta_750, _hi_771, _lo_770, _start_751, _D_reached_772, _changed_783, __changed_783_local_1648, finch_size(_D_bucket_752, 0), finch_size(_G_L_754, 1))
                    __changed_783_local_1648 = glam_release!(__changed_783_local_1648, glam_args)
                    _D_prev_784 = glam_release!(_D_prev_784, glam_args)
                    _D_reached_772 = glam_release!(_D_reached_772, glam_args)
                    _init_arg_820 = glam_size(_active_792, 0)
                    __active_792_alt_819 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_820[]))), Int(_init_arg_820[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_820[])), Finch.PlusOneVector(Int64[])))
                    _init_arg_820 = glam_release!(_init_arg_820, glam_args)
                    __active_792_in_dense_821 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__D_bucket_752_prev_791, __active_792_alt_819, __active_792_in_dense_821, _D_bucket_752, _G_H_757, _G_L_754, _active_792, _bucket_768, _changed_783, _delta_750, _hi_771, _lo_770, _start_751, D, ) = kernel_b9bdbfaf873a4e8e943a221968e499fb(__D_bucket_752_prev_791, __active_792_alt_819, _D_bucket_752, _G_H_757, _G_L_754, _active_792, _bucket_768, _changed_783, _delta_750, _hi_771, _lo_770, _start_751, D, __active_792_in_dense_821)
                    while _changed_783[]
                        _changed_783 = glam_release!(_changed_783, glam_args)
                        _D_bucket_752 = glam_release!(_D_bucket_752, glam_args)
                        _D_prev_784 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                        _D_bucket_752 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                        __lo_770_local_1726 = Finch.Scalar{0.0, Float64}(0.0)
                        __hi_771_local_1729 = Finch.Scalar{0.0, Float64}(0.0)
                        (__D_bucket_752_prev_791, __active_792_alt_819, _D_bucket_752, _D_prev_784, _G_H_757, _G_L_754, _active_792, _bucket_768, _delta_750, _hi_771, _lo_770, _start_751, D, ) = kernel_21b9c2b0ea3a426ebdacbe9a756ed85c(D, _lo_770, _hi_771, __D_bucket_752_prev_791, __active_792_alt_819, _G_H_757, _G_L_754, _active_792, _bucket_768, _delta_750, _start_751, _D_prev_784, _D_bucket_752, __lo_770_local_1726, __hi_771_local_1729, finch_size(D, 0))
                        __active_792_in_dense_821 = glam_release!(__active_792_in_dense_821, glam_args)
                        __hi_771_local_1729 = glam_release!(__hi_771_local_1729, glam_args)
                        __lo_770_local_1726 = glam_release!(__lo_770_local_1726, glam_args)
                        __active_792_size_824 = glam_size(_active_792, 0)
                        __D_bucket_752_stored_825 = glam_dimension_size(_D_bucket_752, 0)
                        __active_792_est_826 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __active_792_use_dense_823 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__D_bucket_752_prev_791, __active_792_alt_819, __active_792_use_dense_823, _D_bucket_752, _D_prev_784, _G_H_757, _G_L_754, _active_792, _bucket_768, _delta_750, _hi_771, _lo_770, _start_751, D, ) = kernel_94a65bcb19ca4029bbc20936c2370b65(__D_bucket_752_stored_825, __active_792_size_824, __D_bucket_752_prev_791, __active_792_alt_819, _D_bucket_752, _D_prev_784, _G_H_757, _G_L_754, _active_792, _bucket_768, _delta_750, _hi_771, _lo_770, _start_751, D, __active_792_est_826, __active_792_use_dense_823)
                        __D_bucket_752_stored_825 = glam_release!(__D_bucket_752_stored_825, glam_args)
                        __active_792_est_826 = glam_release!(__active_792_est_826, glam_args)
                        __active_792_size_824 = glam_release!(__active_792_size_824, glam_args)
                        if __active_792_use_dense_823[]
                            _active_792 = glam_release!(_active_792, glam_args)
                            _active_792 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__D_bucket_752_prev_791, 0), ))
                            __active_792_nnz_count_822 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                            ___active_792_nnz_count_822_local_1839 = Finch.Scalar{0, Int64}(0)
                            (__active_792_alt_819, _D_bucket_752, _D_prev_784, _G_H_757, _G_L_754, _active_792, _bucket_768, _delta_750, _hi_771, _lo_770, _start_751, D, __active_792_nnz_count_822, ) = kernel_9c081a2a113a49069bee22cb9f882b59(__D_bucket_752_prev_791, _D_bucket_752, __active_792_alt_819, _D_prev_784, _G_H_757, _G_L_754, _bucket_768, _delta_750, _hi_771, _lo_770, _start_751, D, _active_792, __active_792_nnz_count_822, ___active_792_nnz_count_822_local_1839, finch_size(__D_bucket_752_prev_791, 0))
                            ___active_792_nnz_count_822_local_1839 = glam_release!(___active_792_nnz_count_822_local_1839, glam_args)
                            __D_bucket_752_prev_791 = glam_release!(__D_bucket_752_prev_791, glam_args)
                            __active_792_use_dense_823 = glam_release!(__active_792_use_dense_823, glam_args)
                            __active_792_stored_827 = glam_nnz(_active_792, __active_792_nnz_count_822, 0)
                            __active_792_nnz_count_822 = glam_release!(__active_792_nnz_count_822, glam_args)
                            __active_792_size_828 = glam_size(_active_792, 0)
                            __active_792_use_dense_823 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            __active_792_to_sparse_829 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            (__active_792_alt_819, __active_792_to_sparse_829, __active_792_use_dense_823, _D_bucket_752, _D_prev_784, _G_H_757, _G_L_754, _active_792, _bucket_768, _delta_750, _hi_771, _lo_770, _start_751, D, ) = kernel_d8254de103c34cd6b651817b9edfe917(__active_792_stored_827, __active_792_size_828, __active_792_alt_819, _D_bucket_752, _D_prev_784, _G_H_757, _G_L_754, _active_792, _bucket_768, _delta_750, _hi_771, _lo_770, _start_751, D, __active_792_use_dense_823, __active_792_to_sparse_829)
                            __active_792_size_828 = glam_release!(__active_792_size_828, glam_args)
                            __active_792_stored_827 = glam_release!(__active_792_stored_827, glam_args)
                            if __active_792_to_sparse_829[]
                                __active_792_to_sparse_829 = glam_release!(__active_792_to_sparse_829, glam_args)
                                __active_792_alt_819 = glam_release!(__active_792_alt_819, glam_args)
                                __active_792_alt_819 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_792, 0), ))
                                (__active_792_alt_819, __active_792_use_dense_823, _D_bucket_752, _D_prev_784, _G_H_757, _G_L_754, _active_792, _bucket_768, _delta_750, _hi_771, _lo_770, _start_751, D, ) = kernel_99b5e7d704234b09b690dae570c139ae(_active_792, __active_792_use_dense_823, _D_bucket_752, _D_prev_784, _G_H_757, _G_L_754, _bucket_768, _delta_750, _hi_771, _lo_770, _start_751, D, __active_792_alt_819, finch_size(_active_792, 0))
                            else
                                __active_792_to_sparse_829 = glam_release!(__active_792_to_sparse_829, glam_args)
                            end
                        else
                            __active_792_alt_819 = glam_release!(__active_792_alt_819, glam_args)
                            __active_792_alt_819 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_bucket_752_prev_791, 0), ))
                            (__active_792_alt_819, __active_792_use_dense_823, _D_bucket_752, _D_prev_784, _G_H_757, _G_L_754, _active_792, _bucket_768, _delta_750, _hi_771, _lo_770, _start_751, D, ) = kernel_af21631430924a479241cee078509cae(__D_bucket_752_prev_791, _D_bucket_752, __active_792_use_dense_823, _D_prev_784, _G_H_757, _G_L_754, _active_792, _bucket_768, _delta_750, _hi_771, _lo_770, _start_751, D, __active_792_alt_819, finch_size(__D_bucket_752_prev_791, 0))
                            __D_bucket_752_prev_791 = glam_release!(__D_bucket_752_prev_791, glam_args)
                        end
                        __active_792_in_dense_821 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __D_bucket_752_prev_791 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_752, 0), ))
                        (__D_bucket_752_prev_791, __active_792_alt_819, __active_792_in_dense_821, __active_792_use_dense_823, _D_bucket_752, _D_prev_784, _G_H_757, _G_L_754, _active_792, _bucket_768, _delta_750, _hi_771, _lo_770, _start_751, D, ) = kernel_497bf21c5e064cdd9553f615ee234992(__active_792_use_dense_823, _D_bucket_752, __active_792_alt_819, _D_prev_784, _G_H_757, _G_L_754, _active_792, _bucket_768, _delta_750, _hi_771, _lo_770, _start_751, D, __active_792_in_dense_821, __D_bucket_752_prev_791, finch_size(_D_bucket_752, 0))
                        if __active_792_use_dense_823[]
                            __active_792_use_dense_823 = glam_release!(__active_792_use_dense_823, glam_args)
                            _D_reached_772 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_L_754, 1), ))
                            (__D_bucket_752_prev_791, __active_792_alt_819, __active_792_in_dense_821, _D_bucket_752, _D_prev_784, _D_reached_772, _G_H_757, _G_L_754, _active_792, _bucket_768, _delta_750, _hi_771, _lo_770, _start_751, D, ) = kernel_eb726ef40b404094b85ae9539ce128a7(_active_792, _G_L_754, __D_bucket_752_prev_791, __active_792_alt_819, __active_792_in_dense_821, _D_bucket_752, _D_prev_784, _G_H_757, _bucket_768, _delta_750, _hi_771, _lo_770, _start_751, D, _D_reached_772, finch_size(_active_792, 0), finch_size(_G_L_754, 1))
                        else
                            __active_792_use_dense_823 = glam_release!(__active_792_use_dense_823, glam_args)
                            _D_reached_772 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_L_754, 1), ))
                            (__D_bucket_752_prev_791, __active_792_alt_819, __active_792_in_dense_821, _D_bucket_752, _D_prev_784, _D_reached_772, _G_H_757, _G_L_754, _active_792, _bucket_768, _delta_750, _hi_771, _lo_770, _start_751, D, ) = kernel_a5a2a43fe7214a5d8a0a99182bcc5c76(__active_792_alt_819, _G_L_754, __D_bucket_752_prev_791, __active_792_in_dense_821, _D_bucket_752, _D_prev_784, _G_H_757, _active_792, _bucket_768, _delta_750, _hi_771, _lo_770, _start_751, D, _D_reached_772, finch_size(__active_792_alt_819, 0), finch_size(_G_L_754, 1))
                        end
                        _changed_783 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __changed_783_local_2130 = Finch.Scalar{false, Bool}(false)
                        (__D_bucket_752_prev_791, __active_792_alt_819, __active_792_in_dense_821, _D_bucket_752, _G_H_757, _G_L_754, _active_792, _bucket_768, _changed_783, _delta_750, _hi_771, _lo_770, _start_751, D, ) = kernel_bf93d2bd18484d6a87484225484492fc(D, _D_reached_772, _D_prev_784, __D_bucket_752_prev_791, __active_792_alt_819, __active_792_in_dense_821, _D_bucket_752, _G_H_757, _G_L_754, _active_792, _bucket_768, _delta_750, _hi_771, _lo_770, _start_751, _changed_783, __changed_783_local_2130, finch_size(D, 0))
                        __changed_783_local_2130 = glam_release!(__changed_783_local_2130, glam_args)
                        _D_prev_784 = glam_release!(_D_prev_784, glam_args)
                        _D_reached_772 = glam_release!(_D_reached_772, glam_args)
                    end
                    _changed_783 = glam_release!(_changed_783, glam_args)
                    __active_792_in_alt_830 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__active_792_in_alt_830, _D_bucket_752, _G_H_757, _G_L_754, _bucket_768, _delta_750, _start_751, D, ) = kernel_4729819c968b4067828287d31c4e8b0c(__active_792_in_dense_821, _D_bucket_752, _G_H_757, _G_L_754, _bucket_768, _delta_750, _start_751, D, __active_792_in_alt_830)
                    __D_bucket_752_prev_791 = glam_release!(__D_bucket_752_prev_791, glam_args)
                    __active_792_alt_819 = glam_release!(__active_792_alt_819, glam_args)
                    __active_792_in_dense_821 = glam_release!(__active_792_in_dense_821, glam_args)
                    _active_792 = glam_release!(_active_792, glam_args)
                    _hi_771 = glam_release!(_hi_771, glam_args)
                    _lo_770 = glam_release!(_lo_770, glam_args)
                    if __active_792_in_alt_830[]
                        __active_792_in_alt_830 = glam_release!(__active_792_in_alt_830, glam_args)
                    else
                        __active_792_in_alt_830 = glam_release!(__active_792_in_alt_830, glam_args)
                    end
                    break
                end
                _changed_783 = glam_release!(_changed_783, glam_args)
                _init_arg_803 = glam_size(_D_bucket_752, 0)
                _hi_771 = glam_release!(_hi_771, glam_args)
                _lo_770 = glam_release!(_lo_770, glam_args)
                __D_bucket_752_prev_793 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_752, 0), ))
                (__D_bucket_752_prev_793, _D_bucket_752, _G_H_757, _G_L_754, _bucket_768, _delta_750, _init_arg_803, _start_751, D, ) = kernel_eea1d75967b04386a76c73ef1d9b3e42(_D_bucket_752, _G_H_757, _G_L_754, _bucket_768, _delta_750, _init_arg_803, _start_751, D, __D_bucket_752_prev_793, finch_size(_D_bucket_752, 0))
                _active_794 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_803[]))), Int(_init_arg_803[])))
                __active_794_nnz_count_845 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
                __active_794_nnz_count_845 = glam_release!(__active_794_nnz_count_845, glam_args)
                _D_reached_heavy_774 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_H_757, 1), ))
                _remaining_769 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                _condition_776 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                __bucket_768_local_2198 = Finch.Scalar{0, Int64}(0)
                __start_751_local_2201 = Finch.Scalar{Inf, Float64}(Inf)
                __delta_750_local_2204 = Finch.Scalar{0.0, Float64}(0.0)
                __remaining_769_local_2207 = Finch.Scalar{0, Int64}(0)
                (__D_bucket_752_prev_793, _D_bucket_752, _G_H_757, _G_L_754, _active_794, _bucket_768, _condition_776, _delta_750, _init_arg_803, _start_751, D, ) = kernel_8d1eeb96378e4f26a29fbdab736d33cb(_D_bucket_752, _G_H_757, D, _bucket_768, _start_751, _delta_750, __D_bucket_752_prev_793, _G_L_754, _active_794, _init_arg_803, _D_reached_heavy_774, _remaining_769, _condition_776, __bucket_768_local_2198, __start_751_local_2201, __delta_750_local_2204, __remaining_769_local_2207, finch_size(_D_bucket_752, 0), finch_size(_G_H_757, 1))
                __bucket_768_local_2198 = glam_release!(__bucket_768_local_2198, glam_args)
                __delta_750_local_2204 = glam_release!(__delta_750_local_2204, glam_args)
                __remaining_769_local_2207 = glam_release!(__remaining_769_local_2207, glam_args)
                __start_751_local_2201 = glam_release!(__start_751_local_2201, glam_args)
                _D_reached_heavy_774 = glam_release!(_D_reached_heavy_774, glam_args)
                _remaining_769 = glam_release!(_remaining_769, glam_args)
                _active_792 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_803[]))), Int(_init_arg_803[])))
                _init_arg_803 = glam_release!(_init_arg_803, glam_args)
                __active_792_nnz_count_822 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
                __active_792_nnz_count_822 = glam_release!(__active_792_nnz_count_822, glam_args)
                _init_arg_843 = glam_size(_active_794, 0)
                __active_794_alt_842 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_843[]))), Int(_init_arg_843[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_843[])), Finch.PlusOneVector(Int64[])))
                _init_arg_843 = glam_release!(_init_arg_843, glam_args)
                __active_794_in_dense_844 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__D_bucket_752_prev_793, __active_794_alt_842, __active_794_in_dense_844, _D_bucket_752, _G_H_757, _G_L_754, _active_792, _active_794, _bucket_768, _condition_776, _delta_750, _start_751, D, ) = kernel_c2a38558d75a43b9ab0346d69dc657b5(__D_bucket_752_prev_793, __active_794_alt_842, _D_bucket_752, _G_H_757, _G_L_754, _active_792, _active_794, _bucket_768, _condition_776, _delta_750, _start_751, D, __active_794_in_dense_844)
                _init_arg_832 = glam_size(_active_792, 0)
                __active_792_alt_831 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_832[]))), Int(_init_arg_832[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_832[])), Finch.PlusOneVector(Int64[])))
                _init_arg_832 = glam_release!(_init_arg_832, glam_args)
                while _condition_776[]
                    _condition_776 = glam_release!(_condition_776, glam_args)
                    _lo_770 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _hi_771 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _changed_783 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__D_bucket_752_prev_793, __active_792_alt_831, __active_794_alt_842, _D_bucket_752, _G_H_757, _G_L_754, _active_792, _active_794, _bucket_768, _changed_783, _delta_750, _hi_771, _lo_770, _start_751, D, ) = kernel_a5ee16f2394241eeafe2e74775ed085d(_start_751, _bucket_768, _delta_750, __D_bucket_752_prev_793, __active_792_alt_831, __active_794_alt_842, _D_bucket_752, _G_H_757, _G_L_754, _active_792, _active_794, D, _lo_770, _hi_771, _changed_783)
                    __active_794_in_dense_844 = glam_release!(__active_794_in_dense_844, glam_args)
                    while _changed_783[]
                        _changed_783 = glam_release!(_changed_783, glam_args)
                        _D_bucket_752 = glam_release!(_D_bucket_752, glam_args)
                        _D_prev_784 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                        _D_bucket_752 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                        __D_bucket_752_prev_791 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                        _D_reached_772 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), ))
                        _changed_783 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __active_792_in_dense_833 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __lo_770_local_2353 = Finch.Scalar{0.0, Float64}(0.0)
                        __hi_771_local_2356 = Finch.Scalar{0.0, Float64}(0.0)
                        __changed_783_local_2359 = Finch.Scalar{false, Bool}(false)
                        (__D_bucket_752_prev_791, __D_bucket_752_prev_793, __active_792_alt_831, __active_792_in_dense_833, __active_794_alt_842, _D_bucket_752, _G_H_757, _G_L_754, _active_792, _active_794, _bucket_768, _changed_783, _delta_750, _hi_771, _lo_770, _start_751, D, ) = kernel_214d47b5e108401b83faa6743160b9c2(D, _lo_770, _hi_771, _G_L_754, __D_bucket_752_prev_793, __active_792_alt_831, __active_794_alt_842, _G_H_757, _active_792, _active_794, _bucket_768, _delta_750, _start_751, _D_prev_784, _D_bucket_752, __D_bucket_752_prev_791, _D_reached_772, _changed_783, __active_792_in_dense_833, __lo_770_local_2353, __hi_771_local_2356, __changed_783_local_2359, finch_size(D, 0))
                        __changed_783_local_2359 = glam_release!(__changed_783_local_2359, glam_args)
                        __hi_771_local_2356 = glam_release!(__hi_771_local_2356, glam_args)
                        __lo_770_local_2353 = glam_release!(__lo_770_local_2353, glam_args)
                        _D_prev_784 = glam_release!(_D_prev_784, glam_args)
                        _D_reached_772 = glam_release!(_D_reached_772, glam_args)
                        while _changed_783[]
                            _changed_783 = glam_release!(_changed_783, glam_args)
                            _D_bucket_752 = glam_release!(_D_bucket_752, glam_args)
                            _D_prev_784 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                            _D_bucket_752 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                            __lo_770_local_2409 = Finch.Scalar{0.0, Float64}(0.0)
                            __hi_771_local_2412 = Finch.Scalar{0.0, Float64}(0.0)
                            (__D_bucket_752_prev_791, __D_bucket_752_prev_793, __active_792_alt_831, __active_794_alt_842, _D_bucket_752, _D_prev_784, _G_H_757, _G_L_754, _active_792, _active_794, _bucket_768, _delta_750, _hi_771, _lo_770, _start_751, D, ) = kernel_fba586d5f77948d48de5858edbf65d7c(D, _lo_770, _hi_771, __D_bucket_752_prev_791, __D_bucket_752_prev_793, __active_792_alt_831, __active_794_alt_842, _G_H_757, _G_L_754, _active_792, _active_794, _bucket_768, _delta_750, _start_751, _D_prev_784, _D_bucket_752, __lo_770_local_2409, __hi_771_local_2412, finch_size(D, 0))
                            __active_792_in_dense_833 = glam_release!(__active_792_in_dense_833, glam_args)
                            __hi_771_local_2412 = glam_release!(__hi_771_local_2412, glam_args)
                            __lo_770_local_2409 = glam_release!(__lo_770_local_2409, glam_args)
                            __active_792_size_835 = glam_size(_active_792, 0)
                            __D_bucket_752_stored_836 = glam_dimension_size(_D_bucket_752, 0)
                            __active_792_est_837 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            __active_792_use_dense_834 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            (__D_bucket_752_prev_791, __D_bucket_752_prev_793, __active_792_alt_831, __active_792_use_dense_834, __active_794_alt_842, _D_bucket_752, _D_prev_784, _G_H_757, _G_L_754, _active_792, _active_794, _bucket_768, _delta_750, _hi_771, _lo_770, _start_751, D, ) = kernel_a9e922c8ca8a47efbc572a1d54f30400(__D_bucket_752_stored_836, __active_792_size_835, __D_bucket_752_prev_791, __D_bucket_752_prev_793, __active_792_alt_831, __active_794_alt_842, _D_bucket_752, _D_prev_784, _G_H_757, _G_L_754, _active_792, _active_794, _bucket_768, _delta_750, _hi_771, _lo_770, _start_751, D, __active_792_est_837, __active_792_use_dense_834)
                            __D_bucket_752_stored_836 = glam_release!(__D_bucket_752_stored_836, glam_args)
                            __active_792_est_837 = glam_release!(__active_792_est_837, glam_args)
                            __active_792_size_835 = glam_release!(__active_792_size_835, glam_args)
                            if __active_792_use_dense_834[]
                                _active_792 = glam_release!(_active_792, glam_args)
                                _active_792 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__D_bucket_752_prev_791, 0), ))
                                __active_792_nnz_count_822 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                                ___active_792_nnz_count_822_local_2555 = Finch.Scalar{0, Int64}(0)
                                (__D_bucket_752_prev_793, __active_792_alt_831, __active_794_alt_842, _D_bucket_752, _D_prev_784, _G_H_757, _G_L_754, _active_792, _active_794, _bucket_768, _delta_750, _hi_771, _lo_770, _start_751, D, __active_792_nnz_count_822, ) = kernel_fc8cabe3b9c44fa7861bff058e35eb3b(__D_bucket_752_prev_791, _D_bucket_752, __D_bucket_752_prev_793, __active_792_alt_831, __active_794_alt_842, _D_prev_784, _G_H_757, _G_L_754, _active_794, _bucket_768, _delta_750, _hi_771, _lo_770, _start_751, D, _active_792, __active_792_nnz_count_822, ___active_792_nnz_count_822_local_2555, finch_size(__D_bucket_752_prev_791, 0))
                                ___active_792_nnz_count_822_local_2555 = glam_release!(___active_792_nnz_count_822_local_2555, glam_args)
                                __D_bucket_752_prev_791 = glam_release!(__D_bucket_752_prev_791, glam_args)
                                __active_792_use_dense_834 = glam_release!(__active_792_use_dense_834, glam_args)
                                __active_792_stored_838 = glam_nnz(_active_792, __active_792_nnz_count_822, 0)
                                __active_792_nnz_count_822 = glam_release!(__active_792_nnz_count_822, glam_args)
                                __active_792_size_839 = glam_size(_active_792, 0)
                                __active_792_use_dense_834 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                                __active_792_to_sparse_840 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                                (__D_bucket_752_prev_793, __active_792_alt_831, __active_792_to_sparse_840, __active_792_use_dense_834, __active_794_alt_842, _D_bucket_752, _D_prev_784, _G_H_757, _G_L_754, _active_792, _active_794, _bucket_768, _delta_750, _hi_771, _lo_770, _start_751, D, ) = kernel_e054ce26be08453da682dfde0fb5bb42(__active_792_stored_838, __active_792_size_839, __D_bucket_752_prev_793, __active_792_alt_831, __active_794_alt_842, _D_bucket_752, _D_prev_784, _G_H_757, _G_L_754, _active_792, _active_794, _bucket_768, _delta_750, _hi_771, _lo_770, _start_751, D, __active_792_use_dense_834, __active_792_to_sparse_840)
                                __active_792_size_839 = glam_release!(__active_792_size_839, glam_args)
                                __active_792_stored_838 = glam_release!(__active_792_stored_838, glam_args)
                                if __active_792_to_sparse_840[]
                                    __active_792_to_sparse_840 = glam_release!(__active_792_to_sparse_840, glam_args)
                                    __active_792_alt_831 = glam_release!(__active_792_alt_831, glam_args)
                                    __active_792_alt_831 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_792, 0), ))
                                    (__D_bucket_752_prev_793, __active_792_alt_831, __active_792_use_dense_834, __active_794_alt_842, _D_bucket_752, _D_prev_784, _G_H_757, _G_L_754, _active_792, _active_794, _bucket_768, _delta_750, _hi_771, _lo_770, _start_751, D, ) = kernel_107ef78e5caf4540bf1158b166150041(_active_792, __D_bucket_752_prev_793, __active_792_use_dense_834, __active_794_alt_842, _D_bucket_752, _D_prev_784, _G_H_757, _G_L_754, _active_794, _bucket_768, _delta_750, _hi_771, _lo_770, _start_751, D, __active_792_alt_831, finch_size(_active_792, 0))
                                else
                                    __active_792_to_sparse_840 = glam_release!(__active_792_to_sparse_840, glam_args)
                                end
                            else
                                __active_792_alt_831 = glam_release!(__active_792_alt_831, glam_args)
                                __active_792_alt_831 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_bucket_752_prev_791, 0), ))
                                (__D_bucket_752_prev_793, __active_792_alt_831, __active_792_use_dense_834, __active_794_alt_842, _D_bucket_752, _D_prev_784, _G_H_757, _G_L_754, _active_792, _active_794, _bucket_768, _delta_750, _hi_771, _lo_770, _start_751, D, ) = kernel_31569fd2454b41e283d97353c9852c07(__D_bucket_752_prev_791, _D_bucket_752, __D_bucket_752_prev_793, __active_792_use_dense_834, __active_794_alt_842, _D_prev_784, _G_H_757, _G_L_754, _active_792, _active_794, _bucket_768, _delta_750, _hi_771, _lo_770, _start_751, D, __active_792_alt_831, finch_size(__D_bucket_752_prev_791, 0))
                                __D_bucket_752_prev_791 = glam_release!(__D_bucket_752_prev_791, glam_args)
                            end
                            __active_792_in_dense_833 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            __D_bucket_752_prev_791 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_752, 0), ))
                            (__D_bucket_752_prev_791, __D_bucket_752_prev_793, __active_792_alt_831, __active_792_in_dense_833, __active_792_use_dense_834, __active_794_alt_842, _D_bucket_752, _D_prev_784, _G_H_757, _G_L_754, _active_792, _active_794, _bucket_768, _delta_750, _hi_771, _lo_770, _start_751, D, ) = kernel_11f9385b41844d1f91ebd60861458963(__active_792_use_dense_834, _D_bucket_752, __D_bucket_752_prev_793, __active_792_alt_831, __active_794_alt_842, _D_prev_784, _G_H_757, _G_L_754, _active_792, _active_794, _bucket_768, _delta_750, _hi_771, _lo_770, _start_751, D, __active_792_in_dense_833, __D_bucket_752_prev_791, finch_size(_D_bucket_752, 0))
                            if __active_792_use_dense_834[]
                                __active_792_use_dense_834 = glam_release!(__active_792_use_dense_834, glam_args)
                                _D_reached_772 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_L_754, 1), ))
                                (__D_bucket_752_prev_791, __D_bucket_752_prev_793, __active_792_alt_831, __active_792_in_dense_833, __active_794_alt_842, _D_bucket_752, _D_prev_784, _D_reached_772, _G_H_757, _G_L_754, _active_792, _active_794, _bucket_768, _delta_750, _hi_771, _lo_770, _start_751, D, ) = kernel_e4e6578c05f449a5ace364b7d14086cc(_active_792, _G_L_754, __D_bucket_752_prev_791, __D_bucket_752_prev_793, __active_792_alt_831, __active_792_in_dense_833, __active_794_alt_842, _D_bucket_752, _D_prev_784, _G_H_757, _active_794, _bucket_768, _delta_750, _hi_771, _lo_770, _start_751, D, _D_reached_772, finch_size(_active_792, 0), finch_size(_G_L_754, 1))
                            else
                                __active_792_use_dense_834 = glam_release!(__active_792_use_dense_834, glam_args)
                                _D_reached_772 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_L_754, 1), ))
                                (__D_bucket_752_prev_791, __D_bucket_752_prev_793, __active_792_alt_831, __active_792_in_dense_833, __active_794_alt_842, _D_bucket_752, _D_prev_784, _D_reached_772, _G_H_757, _G_L_754, _active_792, _active_794, _bucket_768, _delta_750, _hi_771, _lo_770, _start_751, D, ) = kernel_f63e85418405417980b60fa1611dbe2f(__active_792_alt_831, _G_L_754, __D_bucket_752_prev_791, __D_bucket_752_prev_793, __active_792_in_dense_833, __active_794_alt_842, _D_bucket_752, _D_prev_784, _G_H_757, _active_792, _active_794, _bucket_768, _delta_750, _hi_771, _lo_770, _start_751, D, _D_reached_772, finch_size(__active_792_alt_831, 0), finch_size(_G_L_754, 1))
                            end
                            _changed_783 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            __changed_783_local_2909 = Finch.Scalar{false, Bool}(false)
                            (__D_bucket_752_prev_791, __D_bucket_752_prev_793, __active_792_alt_831, __active_792_in_dense_833, __active_794_alt_842, _D_bucket_752, _G_H_757, _G_L_754, _active_792, _active_794, _bucket_768, _changed_783, _delta_750, _hi_771, _lo_770, _start_751, D, ) = kernel_87871616c8bf453cb4c527479fc196db(D, _D_reached_772, _D_prev_784, __D_bucket_752_prev_791, __D_bucket_752_prev_793, __active_792_alt_831, __active_792_in_dense_833, __active_794_alt_842, _D_bucket_752, _G_H_757, _G_L_754, _active_792, _active_794, _bucket_768, _delta_750, _hi_771, _lo_770, _start_751, _changed_783, __changed_783_local_2909, finch_size(D, 0))
                            __changed_783_local_2909 = glam_release!(__changed_783_local_2909, glam_args)
                            _D_prev_784 = glam_release!(_D_prev_784, glam_args)
                            _D_reached_772 = glam_release!(_D_reached_772, glam_args)
                        end
                        _changed_783 = glam_release!(_changed_783, glam_args)
                        __active_792_in_alt_841 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__D_bucket_752_prev_793, __active_792_alt_831, __active_792_in_alt_841, __active_794_alt_842, _D_bucket_752, _G_H_757, _G_L_754, _active_792, _active_794, _bucket_768, _delta_750, _start_751, D, ) = kernel_b28ae104134e4cde90a8a7e3f62d4108(__active_792_in_dense_833, __D_bucket_752_prev_793, __active_792_alt_831, __active_794_alt_842, _D_bucket_752, _G_H_757, _G_L_754, _active_792, _active_794, _bucket_768, _delta_750, _start_751, D, __active_792_in_alt_841)
                        __D_bucket_752_prev_791 = glam_release!(__D_bucket_752_prev_791, glam_args)
                        __active_792_in_dense_833 = glam_release!(__active_792_in_dense_833, glam_args)
                        _hi_771 = glam_release!(_hi_771, glam_args)
                        _lo_770 = glam_release!(_lo_770, glam_args)
                        if __active_792_in_alt_841[]
                            __active_792_in_alt_841 = glam_release!(__active_792_in_alt_841, glam_args)
                            _active_792 = glam_release!(_active_792, glam_args)
                            _active_792 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__active_792_alt_831, 0), ))
                            __active_792_nnz_count_822 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                            ___active_792_nnz_count_822_local_2950 = Finch.Scalar{0, Int64}(0)
                            (__D_bucket_752_prev_793, __active_792_alt_831, __active_794_alt_842, _D_bucket_752, _G_H_757, _G_L_754, _active_792, _active_794, _bucket_768, _delta_750, _start_751, D, __active_792_nnz_count_822, ) = kernel_da6c589b3b974ea9830b81e40cc2cae2(__active_792_alt_831, __D_bucket_752_prev_793, __active_794_alt_842, _D_bucket_752, _G_H_757, _G_L_754, _active_794, _bucket_768, _delta_750, _start_751, D, _active_792, __active_792_nnz_count_822, ___active_792_nnz_count_822_local_2950, finch_size(__active_792_alt_831, 0))
                            ___active_792_nnz_count_822_local_2950 = glam_release!(___active_792_nnz_count_822_local_2950, glam_args)
                            __active_792_nnz_count_822 = glam_release!(__active_792_nnz_count_822, glam_args)
                        else
                            __active_792_in_alt_841 = glam_release!(__active_792_in_alt_841, glam_args)
                        end
                        break
                    end
                    _changed_783 = glam_release!(_changed_783, glam_args)
                    __active_794_size_847 = glam_size(_active_794, 0)
                    _hi_771 = glam_release!(_hi_771, glam_args)
                    _lo_770 = glam_release!(_lo_770, glam_args)
                    __D_bucket_752_stored_848 = glam_dimension_size(_D_bucket_752, 0)
                    __active_794_est_849 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __active_794_use_dense_846 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__D_bucket_752_prev_793, __active_792_alt_831, __active_794_alt_842, __active_794_use_dense_846, _D_bucket_752, _G_H_757, _G_L_754, _active_792, _active_794, _bucket_768, _delta_750, _start_751, D, ) = kernel_aff1bb0cf89a438f8b1cb1ddbbed35e9(__D_bucket_752_stored_848, __active_794_size_847, __D_bucket_752_prev_793, __active_792_alt_831, __active_794_alt_842, _D_bucket_752, _G_H_757, _G_L_754, _active_792, _active_794, _bucket_768, _delta_750, _start_751, D, __active_794_est_849, __active_794_use_dense_846)
                    __D_bucket_752_stored_848 = glam_release!(__D_bucket_752_stored_848, glam_args)
                    __active_794_est_849 = glam_release!(__active_794_est_849, glam_args)
                    __active_794_size_847 = glam_release!(__active_794_size_847, glam_args)
                    if __active_794_use_dense_846[]
                        _active_794 = glam_release!(_active_794, glam_args)
                        _active_794 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__D_bucket_752_prev_793, 0), ))
                        __active_794_nnz_count_845 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        ___active_794_nnz_count_845_local_3034 = Finch.Scalar{0, Int64}(0)
                        (__active_792_alt_831, __active_794_alt_842, _D_bucket_752, _G_H_757, _G_L_754, _active_792, _active_794, _bucket_768, _delta_750, _start_751, D, __active_794_nnz_count_845, ) = kernel_0415df7a85254ef4b6569c9652c8d2f6(__D_bucket_752_prev_793, _D_bucket_752, __active_792_alt_831, __active_794_alt_842, _G_H_757, _G_L_754, _active_792, _bucket_768, _delta_750, _start_751, D, _active_794, __active_794_nnz_count_845, ___active_794_nnz_count_845_local_3034, finch_size(__D_bucket_752_prev_793, 0))
                        ___active_794_nnz_count_845_local_3034 = glam_release!(___active_794_nnz_count_845_local_3034, glam_args)
                        __D_bucket_752_prev_793 = glam_release!(__D_bucket_752_prev_793, glam_args)
                        __active_794_use_dense_846 = glam_release!(__active_794_use_dense_846, glam_args)
                        __active_794_stored_850 = glam_nnz(_active_794, __active_794_nnz_count_845, 0)
                        __active_794_nnz_count_845 = glam_release!(__active_794_nnz_count_845, glam_args)
                        __active_794_size_851 = glam_size(_active_794, 0)
                        __active_794_use_dense_846 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __active_794_to_sparse_852 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__active_792_alt_831, __active_794_alt_842, __active_794_to_sparse_852, __active_794_use_dense_846, _D_bucket_752, _G_H_757, _G_L_754, _active_792, _active_794, _bucket_768, _delta_750, _start_751, D, ) = kernel_164acc156c184a2dbc8378dd56eb3575(__active_794_stored_850, __active_794_size_851, __active_792_alt_831, __active_794_alt_842, _D_bucket_752, _G_H_757, _G_L_754, _active_792, _active_794, _bucket_768, _delta_750, _start_751, D, __active_794_use_dense_846, __active_794_to_sparse_852)
                        __active_794_size_851 = glam_release!(__active_794_size_851, glam_args)
                        __active_794_stored_850 = glam_release!(__active_794_stored_850, glam_args)
                        if __active_794_to_sparse_852[]
                            __active_794_to_sparse_852 = glam_release!(__active_794_to_sparse_852, glam_args)
                            __active_794_alt_842 = glam_release!(__active_794_alt_842, glam_args)
                            __active_794_alt_842 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_794, 0), ))
                            (__active_792_alt_831, __active_794_alt_842, __active_794_use_dense_846, _D_bucket_752, _G_H_757, _G_L_754, _active_792, _active_794, _bucket_768, _delta_750, _start_751, D, ) = kernel_b5c30ac8ca1a4b808794362b242a7223(_active_794, __active_792_alt_831, __active_794_use_dense_846, _D_bucket_752, _G_H_757, _G_L_754, _active_792, _bucket_768, _delta_750, _start_751, D, __active_794_alt_842, finch_size(_active_794, 0))
                        else
                            __active_794_to_sparse_852 = glam_release!(__active_794_to_sparse_852, glam_args)
                        end
                    else
                        __active_794_alt_842 = glam_release!(__active_794_alt_842, glam_args)
                        __active_794_alt_842 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_bucket_752_prev_793, 0), ))
                        (__active_792_alt_831, __active_794_alt_842, __active_794_use_dense_846, _D_bucket_752, _G_H_757, _G_L_754, _active_792, _active_794, _bucket_768, _delta_750, _start_751, D, ) = kernel_a638d9bee5984e679b1b15410c2f2e5f(__D_bucket_752_prev_793, _D_bucket_752, __active_792_alt_831, __active_794_use_dense_846, _G_H_757, _G_L_754, _active_792, _active_794, _bucket_768, _delta_750, _start_751, D, __active_794_alt_842, finch_size(__D_bucket_752_prev_793, 0))
                        __D_bucket_752_prev_793 = glam_release!(__D_bucket_752_prev_793, glam_args)
                    end
                    __active_794_in_dense_844 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __D_bucket_752_prev_793 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_752, 0), ))
                    (__D_bucket_752_prev_793, __active_792_alt_831, __active_794_alt_842, __active_794_in_dense_844, __active_794_use_dense_846, _D_bucket_752, _G_H_757, _G_L_754, _active_792, _active_794, _bucket_768, _delta_750, _start_751, D, ) = kernel_5dcd6d07ad9647f28b82aee671892e9f(__active_794_use_dense_846, _D_bucket_752, __active_792_alt_831, __active_794_alt_842, _G_H_757, _G_L_754, _active_792, _active_794, _bucket_768, _delta_750, _start_751, D, __active_794_in_dense_844, __D_bucket_752_prev_793, finch_size(_D_bucket_752, 0))
                    if __active_794_use_dense_846[]
                        __active_794_use_dense_846 = glam_release!(__active_794_use_dense_846, glam_args)
                        _D_reached_heavy_774 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_H_757, 1), ))
                        (__D_bucket_752_prev_793, __active_792_alt_831, __active_794_alt_842, __active_794_in_dense_844, _D_bucket_752, _D_reached_heavy_774, _G_H_757, _G_L_754, _active_792, _active_794, _bucket_768, _delta_750, _start_751, D, ) = kernel_4d8d4a3d6cd94f8e9e5f435cc2be5a8f(_active_794, _G_H_757, __D_bucket_752_prev_793, __active_792_alt_831, __active_794_alt_842, __active_794_in_dense_844, _D_bucket_752, _G_L_754, _active_792, _bucket_768, _delta_750, _start_751, D, _D_reached_heavy_774, finch_size(_active_794, 0), finch_size(_G_H_757, 1))
                    else
                        __active_794_use_dense_846 = glam_release!(__active_794_use_dense_846, glam_args)
                        _D_reached_heavy_774 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_H_757, 1), ))
                        (__D_bucket_752_prev_793, __active_792_alt_831, __active_794_alt_842, __active_794_in_dense_844, _D_bucket_752, _D_reached_heavy_774, _G_H_757, _G_L_754, _active_792, _active_794, _bucket_768, _delta_750, _start_751, D, ) = kernel_b5df12e2d79a4bb5a1f28adac4fc5049(__active_794_alt_842, _G_H_757, __D_bucket_752_prev_793, __active_792_alt_831, __active_794_in_dense_844, _D_bucket_752, _G_L_754, _active_792, _active_794, _bucket_768, _delta_750, _start_751, D, _D_reached_heavy_774, finch_size(__active_794_alt_842, 0), finch_size(_G_H_757, 1))
                    end
                    _remaining_769 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    _condition_776 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __bucket_768_local_3320 = Finch.Scalar{0, Int64}(0)
                    __start_751_local_3323 = Finch.Scalar{Inf, Float64}(Inf)
                    __delta_750_local_3326 = Finch.Scalar{0.0, Float64}(0.0)
                    __remaining_769_local_3329 = Finch.Scalar{0, Int64}(0)
                    (__D_bucket_752_prev_793, __active_792_alt_831, __active_794_alt_842, __active_794_in_dense_844, _D_bucket_752, _G_H_757, _G_L_754, _active_792, _active_794, _bucket_768, _condition_776, _delta_750, _start_751, D, ) = kernel_35179028ca384bccb9804138f1a359c1(D, _D_reached_heavy_774, _bucket_768, _start_751, _delta_750, __D_bucket_752_prev_793, __active_792_alt_831, __active_794_alt_842, __active_794_in_dense_844, _D_bucket_752, _G_H_757, _G_L_754, _active_792, _active_794, _remaining_769, _condition_776, __bucket_768_local_3320, __start_751_local_3323, __delta_750_local_3326, __remaining_769_local_3329, finch_size(D, 0))
                    __bucket_768_local_3320 = glam_release!(__bucket_768_local_3320, glam_args)
                    __delta_750_local_3326 = glam_release!(__delta_750_local_3326, glam_args)
                    __remaining_769_local_3329 = glam_release!(__remaining_769_local_3329, glam_args)
                    __start_751_local_3323 = glam_release!(__start_751_local_3323, glam_args)
                    _D_reached_heavy_774 = glam_release!(_D_reached_heavy_774, glam_args)
                    _remaining_769 = glam_release!(_remaining_769, glam_args)
                end
                _condition_776 = glam_release!(_condition_776, glam_args)
                __active_794_in_alt_853 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__active_794_in_alt_853, D, ) = kernel_b608bb1249da47abbfd470968d89d3db(__active_794_in_dense_844, D, __active_794_in_alt_853)
                __D_bucket_752_prev_793 = glam_release!(__D_bucket_752_prev_793, glam_args)
                __active_792_alt_831 = glam_release!(__active_792_alt_831, glam_args)
                __active_794_alt_842 = glam_release!(__active_794_alt_842, glam_args)
                __active_794_in_dense_844 = glam_release!(__active_794_in_dense_844, glam_args)
                _D_bucket_752 = glam_release!(_D_bucket_752, glam_args)
                _G_H_757 = glam_release!(_G_H_757, glam_args)
                _G_L_754 = glam_release!(_G_L_754, glam_args)
                _active_792 = glam_release!(_active_792, glam_args)
                _active_794 = glam_release!(_active_794, glam_args)
                _bucket_768 = glam_release!(_bucket_768, glam_args)
                _delta_750 = glam_release!(_delta_750, glam_args)
                _start_751 = glam_release!(_start_751, glam_args)
                if __active_794_in_alt_853[]
                    __active_794_in_alt_853 = glam_release!(__active_794_in_alt_853, glam_args)
                else
                    __active_794_in_alt_853 = glam_release!(__active_794_in_alt_853, glam_args)
                end
                break
            end
            _condition_776 = glam_release!(_condition_776, glam_args)
            _D_bucket_752 = glam_release!(_D_bucket_752, glam_args)
            _G_H_757 = glam_release!(_G_H_757, glam_args)
            _G_L_754 = glam_release!(_G_L_754, glam_args)
            _bucket_768 = glam_release!(_bucket_768, glam_args)
            _delta_750 = glam_release!(_delta_750, glam_args)
            _start_751 = glam_release!(_start_751, glam_args)
        end
    else
        _condition_779 = glam_release!(_condition_779, glam_args)
        _init_arg_788 = glam_size(D, 0)
        _changed_786 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (_changed_786, _init_arg_788, D, G, ) = kernel_6c56e4a58c1c4ac8a91805d531663d86(_init_arg_788, D, G, _changed_786)
        while _changed_786[]
            _changed_786 = glam_release!(_changed_786, glam_args)
            _D_prev_795 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
            (_D_prev_795, _init_arg_788, D, G, ) = kernel_e58a0225789f45ab916086be8522132b(D, _init_arg_788, G, _D_prev_795, finch_size(D, 0))
            _active_796 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_788[]))), Int(_init_arg_788[])))
            _init_arg_788 = glam_release!(_init_arg_788, glam_args)
            __active_796_nnz_count_857 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
            __active_796_nnz_count_857 = glam_release!(__active_796_nnz_count_857, glam_args)
            D_new = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
            _changed_786 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            __changed_786_local_3378 = Finch.Scalar{false, Bool}(false)
            (_D_prev_795, _active_796, _changed_786, D, G, ) = kernel_156228e4f0f544bdae1794791e979499(D, G, _D_prev_795, _active_796, D_new, _changed_786, __changed_786_local_3378, finch_size(D, 0))
            __changed_786_local_3378 = glam_release!(__changed_786_local_3378, glam_args)
            D_new = glam_release!(D_new, glam_args)
            _init_arg_855 = glam_size(_active_796, 0)
            __active_796_alt_854 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_855[]))), Int(_init_arg_855[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_855[])), Finch.PlusOneVector(Int64[])))
            _init_arg_855 = glam_release!(_init_arg_855, glam_args)
            __active_796_in_dense_856 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__active_796_alt_854, __active_796_in_dense_856, _D_prev_795, _active_796, _changed_786, D, G, ) = kernel_5976397d822b45ae8da0b588d0786855(__active_796_alt_854, _D_prev_795, _active_796, _changed_786, D, G, __active_796_in_dense_856)
            while _changed_786[]
                _changed_786 = glam_release!(_changed_786, glam_args)
                __active_796_size_859 = glam_size(_active_796, 0)
                __active_796_in_dense_856 = glam_release!(__active_796_in_dense_856, glam_args)
                _D_stored_860 = glam_dimension_size(D, 0)
                __active_796_est_861 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __active_796_use_dense_858 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__active_796_alt_854, __active_796_use_dense_858, _D_prev_795, _active_796, D, G, ) = kernel_bdba41301e354d1eb169ec61c62daaa4(_D_stored_860, __active_796_size_859, __active_796_alt_854, _D_prev_795, _active_796, D, G, __active_796_est_861, __active_796_use_dense_858)
                __active_796_est_861 = glam_release!(__active_796_est_861, glam_args)
                __active_796_size_859 = glam_release!(__active_796_size_859, glam_args)
                _D_stored_860 = glam_release!(_D_stored_860, glam_args)
                if __active_796_use_dense_858[]
                    _active_796 = glam_release!(_active_796, glam_args)
                    _active_796 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_prev_795, 0), ))
                    __active_796_nnz_count_857 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    ___active_796_nnz_count_857_local_3451 = Finch.Scalar{0, Int64}(0)
                    (__active_796_alt_854, _active_796, D, G, __active_796_nnz_count_857, ) = kernel_223de9babec34e058dc311dbdc9ef469(_D_prev_795, D, __active_796_alt_854, G, _active_796, __active_796_nnz_count_857, ___active_796_nnz_count_857_local_3451, finch_size(_D_prev_795, 0))
                    ___active_796_nnz_count_857_local_3451 = glam_release!(___active_796_nnz_count_857_local_3451, glam_args)
                    __active_796_use_dense_858 = glam_release!(__active_796_use_dense_858, glam_args)
                    _D_prev_795 = glam_release!(_D_prev_795, glam_args)
                    __active_796_stored_862 = glam_nnz(_active_796, __active_796_nnz_count_857, 0)
                    __active_796_nnz_count_857 = glam_release!(__active_796_nnz_count_857, glam_args)
                    __active_796_size_863 = glam_size(_active_796, 0)
                    __active_796_use_dense_858 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __active_796_to_sparse_864 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__active_796_alt_854, __active_796_to_sparse_864, __active_796_use_dense_858, _active_796, D, G, ) = kernel_1e179d71c4db4ba69cbff221a75e17a9(__active_796_stored_862, __active_796_size_863, __active_796_alt_854, _active_796, D, G, __active_796_use_dense_858, __active_796_to_sparse_864)
                    __active_796_size_863 = glam_release!(__active_796_size_863, glam_args)
                    __active_796_stored_862 = glam_release!(__active_796_stored_862, glam_args)
                    if __active_796_to_sparse_864[]
                        __active_796_to_sparse_864 = glam_release!(__active_796_to_sparse_864, glam_args)
                        __active_796_alt_854 = glam_release!(__active_796_alt_854, glam_args)
                        __active_796_alt_854 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_796, 0), ))
                        (__active_796_alt_854, __active_796_use_dense_858, _active_796, D, G, ) = kernel_788a86fc86c74cc9ab730ffd77fe705f(_active_796, __active_796_use_dense_858, D, G, __active_796_alt_854, finch_size(_active_796, 0))
                    else
                        __active_796_to_sparse_864 = glam_release!(__active_796_to_sparse_864, glam_args)
                    end
                else
                    __active_796_alt_854 = glam_release!(__active_796_alt_854, glam_args)
                    __active_796_alt_854 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_prev_795, 0), ))
                    (__active_796_alt_854, __active_796_use_dense_858, _active_796, D, G, ) = kernel_30d2217a51d847bd9e51acdd8a9e11fc(_D_prev_795, D, __active_796_use_dense_858, _active_796, G, __active_796_alt_854, finch_size(_D_prev_795, 0))
                    _D_prev_795 = glam_release!(_D_prev_795, glam_args)
                end
                __active_796_in_dense_856 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                _D_prev_795 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                (__active_796_alt_854, __active_796_in_dense_856, __active_796_use_dense_858, _D_prev_795, _active_796, D, G, ) = kernel_46a0443cd87544048dae16090a582dbf(__active_796_use_dense_858, D, __active_796_alt_854, _active_796, G, __active_796_in_dense_856, _D_prev_795, finch_size(D, 0))
                if __active_796_use_dense_858[]
                    __active_796_use_dense_858 = glam_release!(__active_796_use_dense_858, glam_args)
                    D_new = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(G, 1), ))
                    (__active_796_alt_854, __active_796_in_dense_856, _D_prev_795, _active_796, D, D_new, G, ) = kernel_a4a6cef3051346f0996a19404e1cecc6(_active_796, G, __active_796_alt_854, __active_796_in_dense_856, _D_prev_795, D, D_new, finch_size(_active_796, 0), finch_size(G, 1))
                else
                    __active_796_use_dense_858 = glam_release!(__active_796_use_dense_858, glam_args)
                    D_new = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(G, 1), ))
                    (__active_796_alt_854, __active_796_in_dense_856, _D_prev_795, _active_796, D, D_new, G, ) = kernel_af2e98ceb37b48509d10dd6d7b1a2203(__active_796_alt_854, G, __active_796_in_dense_856, _D_prev_795, _active_796, D, D_new, finch_size(__active_796_alt_854, 0), finch_size(G, 1))
                end
                _changed_786 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                __changed_786_local_3602 = Finch.Scalar{false, Bool}(false)
                (__active_796_alt_854, __active_796_in_dense_856, _D_prev_795, _active_796, _changed_786, D, G, ) = kernel_ec2c92dd83f849b081cacfe7bf24d1e1(D, D_new, _D_prev_795, __active_796_alt_854, __active_796_in_dense_856, _active_796, G, _changed_786, __changed_786_local_3602, finch_size(D, 0))
                __changed_786_local_3602 = glam_release!(__changed_786_local_3602, glam_args)
                D_new = glam_release!(D_new, glam_args)
            end
            _changed_786 = glam_release!(_changed_786, glam_args)
            __active_796_in_alt_865 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__active_796_in_alt_865, D, ) = kernel_b608bb1249da47abbfd470968d89d3db(__active_796_in_dense_856, D, __active_796_in_alt_865)
            __active_796_alt_854 = glam_release!(__active_796_alt_854, glam_args)
            __active_796_in_dense_856 = glam_release!(__active_796_in_dense_856, glam_args)
            _D_prev_795 = glam_release!(_D_prev_795, glam_args)
            _active_796 = glam_release!(_active_796, glam_args)
            if __active_796_in_alt_865[]
                __active_796_in_alt_865 = glam_release!(__active_796_in_alt_865, glam_args)
            else
                __active_796_in_alt_865 = glam_release!(__active_796_in_alt_865, glam_args)
            end
            break
        end
        _changed_786 = glam_release!(_changed_786, glam_args)
        _init_arg_788 = glam_release!(_init_arg_788, glam_args)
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
