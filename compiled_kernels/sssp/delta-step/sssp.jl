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
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), source :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #ok#13056 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#13057 :: FiberTensorFType(ElementLevelFType(fv=False)), ##ok#13056_local#13082 :: LocalScalarFType(_fill_value=StaticFill(np.True_), _element_type=finch.bool)
# produces: #condition#13057, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(true, Bool[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Scalar{true, Bool}(true)
        v7 = 1
        v8 = 1
    Finch.@finch_kernel function kernel_d11041cb1bec4715b0b2502e255715a7(v0,v1,v2,v3,v4,v5,v7,v8)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#13028 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13029 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##start#13029_local#13097 :: LocalScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: #delta#13028, #start#13029, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v4 = Finch.Scalar{Inf, Float64}(Inf)
        v5 = 1
    Finch.@finch_kernel function kernel_3518cd29e08146148a801b5a10e48e56(v0,v1,v2,v3,v4,v5)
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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#13028 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#13030 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #start#13029 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #ok#13038 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#13055 :: FiberTensorFType(ElementLevelFType(fv=False)), ##delta#13028_local#13129 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##ok#13038_local#13132 :: LocalScalarFType(_fill_value=StaticFill(np.True_), _element_type=finch.bool)
# produces: #D_bucket#13030, #condition#13055, #delta#13028, #start#13029, D, G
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
    Finch.@finch_kernel function kernel_54900bf80c7b4c2ea88426a269cd1984(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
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
# arguments: #delta#13028 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13029 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#13039 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#13040 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#13045 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #bucket#13039, #condition#13045, #delta#13028, #start#13029, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_f25e632f71c7450c836a7f200cd4c4f8(v0,v1,v2,v3,v4,v5,v6)
        v4[] := 0
        v5[] := 1
        v6 .= false
        v6[] <<Finch.initwrite(false)>>= (v5[] > 0)
        return v4,v6,v0,v1,v2,v3
    end
end)

# block kernel 4
# arguments: #start#13029 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#13039 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13028 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#13041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13042 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #changed#13058 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #bucket#13039, #changed#13058, #delta#13028, #hi#13042, #lo#13041, #start#13029, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_0aed5991e4724ed08c72c5a6a94f69f4(v0,v1,v2,v3,v4,v5,v6,v7)
        v5[] := (v0[] + (v1[] * v2[]))
        v6[] := (v0[] + ((v1[] + 1) * v2[]))
        v7[] := true
        return v1,v7,v2,v6,v5,v0,v3,v4
    end
end)

# block kernel 5
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#13041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13042 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#13039 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13028 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13029 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_prev#13059 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#13030 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13043 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #changed#13058 :: FiberTensorFType(ElementLevelFType(fv=False)), ##lo#13041_local#13240 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#13042_local#13243 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##changed#13058_local#13246 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: #bucket#13039, #changed#13058, #delta#13028, #hi#13042, #lo#13041, #start#13029, D, G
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
    Finch.@finch_kernel function kernel_60780c49eee142cf8b7173abc82f3a50(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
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
# arguments: #bucket#13039 :: FiberTensorFType(ElementLevelFType(fv=0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #start#13029 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#13028 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #remaining#13040 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#13045 :: FiberTensorFType(ElementLevelFType(fv=False)), ##bucket#13039_local#13267 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64), ##start#13029_local#13270 :: LocalScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64), ##delta#13028_local#13273 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##remaining#13040_local#13276 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: #bucket#13039, #condition#13045, #delta#13028, #start#13029, D, G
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
    Finch.@finch_kernel function kernel_e1298fceb1ce4ae89154cb31a464652e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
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
# arguments: #delta#13028 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#13030 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #start#13029 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#13032 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#13035 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#13046 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#13047 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#13054 :: FiberTensorFType(ElementLevelFType(fv=False)), ##delta#13028_local#13184 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: #D_bucket#13030, #G_H#13035, #G_L#13032, #bucket#13046, #condition#13054, #delta#13028, #start#13029, D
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
    Finch.@finch_kernel function kernel_8d5c00f59f1f4ce0a756edf1e5f792eb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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
# arguments: #start#13029 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#13046 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13028 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#13030 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13035 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13032 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#13048 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13049 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #changed#13061 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#13030, #G_H#13035, #G_L#13032, #bucket#13046, #changed#13061, #delta#13028, #hi#13049, #lo#13048, #start#13029, D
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
    Finch.@finch_kernel function kernel_6ab7aabfc11448089b23826fda224295(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v7[] := (v0[] + (v1[] * v2[]))
        v8[] := (v0[] + ((v1[] + 1) * v2[]))
        v9[] := true
        return v3,v4,v5,v1,v9,v2,v8,v7,v0,v6
    end
end)

# block kernel 9
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#13048 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13049 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#13032 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#13035 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#13046 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13028 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13029 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_prev#13062 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#13030 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13050 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #changed#13061 :: FiberTensorFType(ElementLevelFType(fv=False)), ##lo#13048_local#13343 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#13049_local#13346 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##changed#13061_local#13349 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: #D_bucket#13030, #G_H#13035, #G_L#13032, #bucket#13046, #changed#13061, #delta#13028, #hi#13049, #lo#13048, #start#13029, D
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
    Finch.@finch_kernel function kernel_178846cf1135466da0bb599f17fca95c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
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
# arguments: #D_bucket#13030 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13035 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13046 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#13029 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#13028 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#13032 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#13052 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #remaining#13047 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#13054 :: FiberTensorFType(ElementLevelFType(fv=False)), ##bucket#13046_local#13383 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64), ##start#13029_local#13386 :: LocalScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64), ##delta#13028_local#13389 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##remaining#13047_local#13392 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: #D_bucket#13030, #G_H#13035, #G_L#13032, #bucket#13046, #condition#13054, #delta#13028, #start#13029, D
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
    Finch.@finch_kernel function kernel_8e7371c553cf47df8c0a28e3bb3f193e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#13064 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #changed#13064, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_f5be070895544c848c9472da24aa340d(v0,v1,v2)
        v2[] := true
        return v2,v0,v1
    end
end)

# block kernel 12
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#13065 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #changed#13064 :: FiberTensorFType(ElementLevelFType(fv=False)), ##changed#13064_local#13415 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: #changed#13064, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = 1
    Finch.@finch_kernel function kernel_385e40c1905a4d78b81b5b38c7b89b22(v0,v1,v2,v3,v4,v5,v6)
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
    local nG0, D, _ok_13056, _condition_13057, __ok_13056_local_13082, _delta_13028, _start_13029, __start_13029_local_13097, _init_arg_13031, _D_bucket_13030, _ok_13038, _condition_13055, __delta_13028_local_13129, __ok_13038_local_13132, _bucket_13039, _remaining_13040, _condition_13045, _lo_13041, _hi_13042, _changed_13058, _D_prev_13059, _D_reached_13043, __lo_13041_local_13240, __hi_13042_local_13243, __changed_13058_local_13246, __bucket_13039_local_13267, __start_13029_local_13270, __delta_13028_local_13273, __remaining_13040_local_13276, _G_L_13032, _G_H_13035, _bucket_13046, _remaining_13047, _condition_13054, __delta_13028_local_13184, _lo_13048, _hi_13049, _changed_13061, _D_prev_13062, _D_reached_13050, __lo_13048_local_13343, __hi_13049_local_13346, __changed_13061_local_13349, _D_reached_heavy_13052, __bucket_13046_local_13383, __start_13029_local_13386, __delta_13028_local_13389, __remaining_13047_local_13392, _changed_13064, _D_prev_13065, D_new, __changed_13064_local_13415
    glam_args = (G, source, )
    nG0 = glam_size(G, 0)
    D = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(nG0[]))), Int(nG0[])))
    nG0 = glam_release!(nG0, glam_args)
    _ok_13056 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _condition_13057 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    __ok_13056_local_13082 = Finch.Scalar{true, Bool}(true)
    (_condition_13057, D, G, ) = kernel_d11041cb1bec4715b0b2502e255715a7(D, source, G, _ok_13056, _condition_13057, __ok_13056_local_13082, finch_size(G, 0), finch_size(G, 1))
    __ok_13056_local_13082 = glam_release!(__ok_13056_local_13082, glam_args)
    _ok_13056 = glam_release!(_ok_13056, glam_args)
    if _condition_13057[]
        _condition_13057 = glam_release!(_condition_13057, glam_args)
        _delta_13028 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        _start_13029 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        __start_13029_local_13097 = Finch.Scalar{Inf, Float64}(Inf)
        (_delta_13028, _start_13029, D, G, ) = kernel_3518cd29e08146148a801b5a10e48e56(D, G, _delta_13028, _start_13029, __start_13029_local_13097, finch_size(D, 0))
        __start_13029_local_13097 = glam_release!(__start_13029_local_13097, glam_args)
        _init_arg_13031 = glam_size(D, 0)
        _D_bucket_13030 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_13031[]))), Int(_init_arg_13031[])))
        _init_arg_13031 = glam_release!(_init_arg_13031, glam_args)
        _ok_13038 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        _condition_13055 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        __delta_13028_local_13129 = Finch.Scalar{0.0, Float64}(0.0)
        __ok_13038_local_13132 = Finch.Scalar{true, Bool}(true)
        (_D_bucket_13030, _condition_13055, _delta_13028, _start_13029, D, G, ) = kernel_54900bf80c7b4c2ea88426a269cd1984(G, _delta_13028, _D_bucket_13030, _start_13029, D, _ok_13038, _condition_13055, __delta_13028_local_13129, __ok_13038_local_13132, finch_size(G, 0), finch_size(G, 1))
        __delta_13028_local_13129 = glam_release!(__delta_13028_local_13129, glam_args)
        __ok_13038_local_13132 = glam_release!(__ok_13038_local_13132, glam_args)
        _ok_13038 = glam_release!(_ok_13038, glam_args)
        if _condition_13055[]
            _condition_13055 = glam_release!(_condition_13055, glam_args)
            _bucket_13039 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _remaining_13040 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _condition_13045 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (_bucket_13039, _condition_13045, _delta_13028, _start_13029, D, G, ) = kernel_f25e632f71c7450c836a7f200cd4c4f8(_delta_13028, _start_13029, D, G, _bucket_13039, _remaining_13040, _condition_13045)
            _D_bucket_13030 = glam_release!(_D_bucket_13030, glam_args)
            _remaining_13040 = glam_release!(_remaining_13040, glam_args)
            while _condition_13045[]
                _condition_13045 = glam_release!(_condition_13045, glam_args)
                _lo_13041 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _hi_13042 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _changed_13058 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (_bucket_13039, _changed_13058, _delta_13028, _hi_13042, _lo_13041, _start_13029, D, G, ) = kernel_0aed5991e4724ed08c72c5a6a94f69f4(_start_13029, _bucket_13039, _delta_13028, D, G, _lo_13041, _hi_13042, _changed_13058)
                while _changed_13058[]
                    _changed_13058 = glam_release!(_changed_13058, glam_args)
                    _D_prev_13059 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                    _D_bucket_13030 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                    _D_reached_13043 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), ))
                    _changed_13058 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __lo_13041_local_13240 = Finch.Scalar{0.0, Float64}(0.0)
                    __hi_13042_local_13243 = Finch.Scalar{0.0, Float64}(0.0)
                    __changed_13058_local_13246 = Finch.Scalar{false, Bool}(false)
                    (_bucket_13039, _changed_13058, _delta_13028, _hi_13042, _lo_13041, _start_13029, D, G, ) = kernel_60780c49eee142cf8b7173abc82f3a50(D, _lo_13041, _hi_13042, G, _bucket_13039, _delta_13028, _start_13029, _D_prev_13059, _D_bucket_13030, _D_reached_13043, _changed_13058, __lo_13041_local_13240, __hi_13042_local_13243, __changed_13058_local_13246, finch_size(D, 0))
                    __changed_13058_local_13246 = glam_release!(__changed_13058_local_13246, glam_args)
                    __hi_13042_local_13243 = glam_release!(__hi_13042_local_13243, glam_args)
                    __lo_13041_local_13240 = glam_release!(__lo_13041_local_13240, glam_args)
                    _D_bucket_13030 = glam_release!(_D_bucket_13030, glam_args)
                    _D_prev_13059 = glam_release!(_D_prev_13059, glam_args)
                    _D_reached_13043 = glam_release!(_D_reached_13043, glam_args)
                end
                _changed_13058 = glam_release!(_changed_13058, glam_args)
                _remaining_13040 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                _condition_13045 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                __bucket_13039_local_13267 = Finch.Scalar{0, Int64}(0)
                __start_13029_local_13270 = Finch.Scalar{Inf, Float64}(Inf)
                __delta_13028_local_13273 = Finch.Scalar{0.0, Float64}(0.0)
                __remaining_13040_local_13276 = Finch.Scalar{0, Int64}(0)
                (_bucket_13039, _condition_13045, _delta_13028, _start_13029, D, G, ) = kernel_e1298fceb1ce4ae89154cb31a464652e(_bucket_13039, D, _start_13029, _delta_13028, G, _remaining_13040, _condition_13045, __bucket_13039_local_13267, __start_13029_local_13270, __delta_13028_local_13273, __remaining_13040_local_13276, finch_size(D, 0))
                __bucket_13039_local_13267 = glam_release!(__bucket_13039_local_13267, glam_args)
                __delta_13028_local_13273 = glam_release!(__delta_13028_local_13273, glam_args)
                __remaining_13040_local_13276 = glam_release!(__remaining_13040_local_13276, glam_args)
                __start_13029_local_13270 = glam_release!(__start_13029_local_13270, glam_args)
                _hi_13042 = glam_release!(_hi_13042, glam_args)
                _lo_13041 = glam_release!(_lo_13041, glam_args)
                _remaining_13040 = glam_release!(_remaining_13040, glam_args)
            end
            _condition_13045 = glam_release!(_condition_13045, glam_args)
            _bucket_13039 = glam_release!(_bucket_13039, glam_args)
            _delta_13028 = glam_release!(_delta_13028, glam_args)
            _start_13029 = glam_release!(_start_13029, glam_args)
        else
            _condition_13055 = glam_release!(_condition_13055, glam_args)
            _G_L_13032 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            _G_H_13035 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            _bucket_13046 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _remaining_13047 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _condition_13054 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            __delta_13028_local_13184 = Finch.Scalar{0.0, Float64}(0.0)
            (_D_bucket_13030, _G_H_13035, _G_L_13032, _bucket_13046, _condition_13054, _delta_13028, _start_13029, D, ) = kernel_8d5c00f59f1f4ce0a756edf1e5f792eb(_delta_13028, G, _D_bucket_13030, _start_13029, D, _G_L_13032, _G_H_13035, _bucket_13046, _remaining_13047, _condition_13054, __delta_13028_local_13184, finch_size(G, 0), finch_size(G, 1))
            __delta_13028_local_13184 = glam_release!(__delta_13028_local_13184, glam_args)
            _remaining_13047 = glam_release!(_remaining_13047, glam_args)
            while _condition_13054[]
                _condition_13054 = glam_release!(_condition_13054, glam_args)
                _lo_13048 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _hi_13049 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _changed_13061 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (_D_bucket_13030, _G_H_13035, _G_L_13032, _bucket_13046, _changed_13061, _delta_13028, _hi_13049, _lo_13048, _start_13029, D, ) = kernel_6ab7aabfc11448089b23826fda224295(_start_13029, _bucket_13046, _delta_13028, _D_bucket_13030, _G_H_13035, _G_L_13032, D, _lo_13048, _hi_13049, _changed_13061)
                while _changed_13061[]
                    _changed_13061 = glam_release!(_changed_13061, glam_args)
                    _D_bucket_13030 = glam_release!(_D_bucket_13030, glam_args)
                    _D_prev_13062 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                    _D_bucket_13030 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                    _D_reached_13050 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), ))
                    _changed_13061 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __lo_13048_local_13343 = Finch.Scalar{0.0, Float64}(0.0)
                    __hi_13049_local_13346 = Finch.Scalar{0.0, Float64}(0.0)
                    __changed_13061_local_13349 = Finch.Scalar{false, Bool}(false)
                    (_D_bucket_13030, _G_H_13035, _G_L_13032, _bucket_13046, _changed_13061, _delta_13028, _hi_13049, _lo_13048, _start_13029, D, ) = kernel_178846cf1135466da0bb599f17fca95c(D, _lo_13048, _hi_13049, _G_L_13032, _G_H_13035, _bucket_13046, _delta_13028, _start_13029, _D_prev_13062, _D_bucket_13030, _D_reached_13050, _changed_13061, __lo_13048_local_13343, __hi_13049_local_13346, __changed_13061_local_13349, finch_size(D, 0))
                    __changed_13061_local_13349 = glam_release!(__changed_13061_local_13349, glam_args)
                    __hi_13049_local_13346 = glam_release!(__hi_13049_local_13346, glam_args)
                    __lo_13048_local_13343 = glam_release!(__lo_13048_local_13343, glam_args)
                    _D_prev_13062 = glam_release!(_D_prev_13062, glam_args)
                    _D_reached_13050 = glam_release!(_D_reached_13050, glam_args)
                end
                _changed_13061 = glam_release!(_changed_13061, glam_args)
                _D_reached_heavy_13052 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_H_13035, 1), ))
                _remaining_13047 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                _condition_13054 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                __bucket_13046_local_13383 = Finch.Scalar{0, Int64}(0)
                __start_13029_local_13386 = Finch.Scalar{Inf, Float64}(Inf)
                __delta_13028_local_13389 = Finch.Scalar{0.0, Float64}(0.0)
                __remaining_13047_local_13392 = Finch.Scalar{0, Int64}(0)
                (_D_bucket_13030, _G_H_13035, _G_L_13032, _bucket_13046, _condition_13054, _delta_13028, _start_13029, D, ) = kernel_8e7371c553cf47df8c0a28e3bb3f193e(_D_bucket_13030, _G_H_13035, D, _bucket_13046, _start_13029, _delta_13028, _G_L_13032, _D_reached_heavy_13052, _remaining_13047, _condition_13054, __bucket_13046_local_13383, __start_13029_local_13386, __delta_13028_local_13389, __remaining_13047_local_13392, finch_size(_D_bucket_13030, 0), finch_size(_G_H_13035, 1))
                __bucket_13046_local_13383 = glam_release!(__bucket_13046_local_13383, glam_args)
                __delta_13028_local_13389 = glam_release!(__delta_13028_local_13389, glam_args)
                __remaining_13047_local_13392 = glam_release!(__remaining_13047_local_13392, glam_args)
                __start_13029_local_13386 = glam_release!(__start_13029_local_13386, glam_args)
                _D_reached_heavy_13052 = glam_release!(_D_reached_heavy_13052, glam_args)
                _hi_13049 = glam_release!(_hi_13049, glam_args)
                _lo_13048 = glam_release!(_lo_13048, glam_args)
                _remaining_13047 = glam_release!(_remaining_13047, glam_args)
            end
            _condition_13054 = glam_release!(_condition_13054, glam_args)
            _D_bucket_13030 = glam_release!(_D_bucket_13030, glam_args)
            _G_H_13035 = glam_release!(_G_H_13035, glam_args)
            _G_L_13032 = glam_release!(_G_L_13032, glam_args)
            _bucket_13046 = glam_release!(_bucket_13046, glam_args)
            _delta_13028 = glam_release!(_delta_13028, glam_args)
            _start_13029 = glam_release!(_start_13029, glam_args)
        end
    else
        _condition_13057 = glam_release!(_condition_13057, glam_args)
        _changed_13064 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (_changed_13064, D, G, ) = kernel_f5be070895544c848c9472da24aa340d(D, G, _changed_13064)
        while _changed_13064[]
            _changed_13064 = glam_release!(_changed_13064, glam_args)
            _D_prev_13065 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
            D_new = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
            _changed_13064 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            __changed_13064_local_13415 = Finch.Scalar{false, Bool}(false)
            (_changed_13064, D, G, ) = kernel_385e40c1905a4d78b81b5b38c7b89b22(D, G, _D_prev_13065, D_new, _changed_13064, __changed_13064_local_13415, finch_size(D, 0))
            __changed_13064_local_13415 = glam_release!(__changed_13064_local_13415, glam_args)
            _D_prev_13065 = glam_release!(_D_prev_13065, glam_args)
            D_new = glam_release!(D_new, glam_args)
        end
        _changed_13064 = glam_release!(_changed_13064, glam_args)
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
