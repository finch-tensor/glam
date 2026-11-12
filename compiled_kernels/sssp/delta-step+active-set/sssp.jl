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
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), source :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #ok#104 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#105 :: FiberTensorFType(ElementLevelFType(fv=False)), ##ok#104_local#148 :: LocalScalarFType(_fill_value=StaticFill(np.True_), _element_type=finch.bool)
# produces: #condition#105, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(true, Bool[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Scalar{true, Bool}(true)
        v7 = 1
        v8 = 1
    Finch.@finch_kernel function kernel_9e2f04885952477aa9edd7afe6381664(v0,v1,v2,v3,v4,v5,v7,v8)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#76 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#77 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##start#77_local#163 :: LocalScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: #delta#76, #start#77, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v4 = Finch.Scalar{Inf, Float64}(Inf)
        v5 = 1
    Finch.@finch_kernel function kernel_56893c05ace64d0cb10a4a0e44fb265c(v0,v1,v2,v3,v4,v5)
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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#76 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#78 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #start#77 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #ok#86 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#103 :: FiberTensorFType(ElementLevelFType(fv=False)), ##delta#76_local#195 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##ok#86_local#198 :: LocalScalarFType(_fill_value=StaticFill(np.True_), _element_type=finch.bool)
# produces: #D_bucket#78, #condition#103, #delta#76, #start#77, D, G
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
    Finch.@finch_kernel function kernel_0f81662fae6c4cd48ca81854f99c6cb4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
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
# arguments: #delta#76 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#77 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#87 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#88 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#93 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #bucket#87, #condition#93, #delta#76, #start#77, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_8ec8cb32645e4cd28cef652ae569ead5(v0,v1,v2,v3,v4,v5,v6)
        v4[] := 0
        v5[] := 1
        v6 .= false
        v6[] <<Finch.initwrite(false)>>= (v5[] > 0)
        return v4,v6,v0,v1,v2,v3
    end
end)

# block kernel 4
# arguments: #start#77 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#87 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#76 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#89 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#90 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #changed#106 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #bucket#87, #changed#106, #delta#76, #hi#90, #lo#89, #start#77, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_f08c1a23cb084ebe9c17ed72cdeaed39(v0,v1,v2,v3,v4,v5,v6,v7)
        v5[] := (v0[] + (v1[] * v2[]))
        v6[] := (v0[] + ((v1[] + 1) * v2[]))
        v7[] := true
        return v1,v7,v2,v6,v5,v0,v3,v4
    end
end)

# block kernel 5
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#89 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#90 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#87 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#76 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#77 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_prev#107 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#78 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#91 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #changed#106 :: FiberTensorFType(ElementLevelFType(fv=False)), ##lo#89_local#306 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#90_local#309 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##changed#106_local#312 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##D_bucket#78_prev#115, #bucket#87, #changed#106, #delta#76, #hi#90, #lo#89, #start#77, D, G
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
    Finch.@finch_kernel function kernel_a02b5f2f894347c8b061b20976b04596(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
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
            v13[] |= ifelse(!isequal(v9[v27],Inf),!isequal(v0[v27],v7[v27]),false)
        end
        v10 .= false
        v10[] := v13[]
        return v8,v4,v10,v5,v2,v1,v6,v0,v3
    end
end)

# block kernel 6
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#89 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#90 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#78_prev#115 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#87 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#76 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#77 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_prev#107 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#78 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#116 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_reached#91 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #changed#106 :: FiberTensorFType(ElementLevelFType(fv=False)), ##lo#89_local#387 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#90_local#390 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##changed#106_local#393 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##D_bucket#78_prev#115, #bucket#87, #changed#106, #delta#76, #hi#90, #lo#89, #start#77, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{false, Bool}(false)
        v16 = 1
    Finch.@finch_kernel function kernel_c48df4663d844c50993dfb638bf470a4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v13 .= 0.0
        v13[] := v1[]
        v14 .= 0.0
        v14[] := v2[]
        v8 .= Inf
        v9 .= Inf
        for v24 = 1:v16
            let v25 = v0[v24]
                v8[v24] <<Finch.initwrite(Inf)>>= v25
                v9[v24] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v25 >= v13[]),(v25 < v14[])),v25,Inf)
            end
        end
        v10 .= false
        for v26 = 1:v16
            let v27 = v9[v26]
                let v28 = v3[v26]
                    if !isequal(!isequal(v28,v27),false)
                        v10[v26] <<Finch.initwrite(false)>>= !isequal(v28,v27)
                    end
                end
            end
        end
        v11 .= Inf
        for v29 = 1:v16
            let v30 = v9[v29]
                let v31 = v10[v29]
                    if v31
                        v3[v29] := v30
                    end
                    if !isequal(v31,false)
                        if !isequal(v30,Inf)
                            for v32 = 1:v16
                                let v33 = v4[v32,v29]
                                    if !isequal((ifelse(v31,0,Inf) + v30 + v33),Inf)
                                        v11[v32] <<min>>= (ifelse(v31,0,Inf) + v30 + v33)
                                    end
                                end
                            end
                        end
                    end
                end
            end
        end
        for v34 = 1:v16
            v0[v34] <<min>>= v11[v34]
        end
        v15 .= false
        for v35 = 1:v16
            v15[] |= ifelse(!isequal(v11[v35],Inf),!isequal(v0[v35],v8[v35]),false)
        end
        v12 .= false
        v12[] := v15[]
        return v3,v5,v12,v6,v2,v1,v7,v0,v4
    end
end)

# block kernel 7
# arguments: #bucket#87 :: FiberTensorFType(ElementLevelFType(fv=0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #start#77 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#76 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #remaining#88 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#93 :: FiberTensorFType(ElementLevelFType(fv=False)), ##bucket#87_local#333 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64), ##start#77_local#336 :: LocalScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64), ##delta#76_local#339 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##remaining#88_local#342 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: #bucket#87, #condition#93, #delta#76, #start#77, D, G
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
    Finch.@finch_kernel function kernel_ffb282b0291f4f7096dec437f104d612(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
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

# block kernel 8
# arguments: #delta#76 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#78 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #start#77 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#80 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#83 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#94 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#95 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#102 :: FiberTensorFType(ElementLevelFType(fv=False)), ##delta#76_local#250 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: #D_bucket#78, #G_H#83, #G_L#80, #bucket#94, #condition#102, #delta#76, #start#77, D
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
    Finch.@finch_kernel function kernel_e3f05dd1d6894db3a3713f2397614c01(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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

# block kernel 9
# arguments: #start#77 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#94 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#76 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#78 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#83 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#80 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#96 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#97 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #changed#109 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#78, #G_H#83, #G_L#80, #bucket#94, #changed#109, #delta#76, #hi#97, #lo#96, #start#77, D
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
    Finch.@finch_kernel function kernel_35e48234ca834c83b9e708ed920388dc(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v7[] := (v0[] + (v1[] * v2[]))
        v8[] := (v0[] + ((v1[] + 1) * v2[]))
        v9[] := true
        return v3,v4,v5,v1,v9,v2,v8,v7,v0,v6
    end
end)

# block kernel 10
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#96 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#97 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#80 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#83 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#94 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#76 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#77 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_prev#110 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#78 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#78_prev#117 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#98 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #changed#109 :: FiberTensorFType(ElementLevelFType(fv=False)), ##lo#96_local#464 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#97_local#467 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##changed#109_local#470 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##D_bucket#78_prev#117, #D_bucket#78, #G_H#83, #G_L#80, #bucket#94, #changed#109, #delta#76, #hi#97, #lo#96, #start#77, D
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
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{false, Bool}(false)
        v16 = 1
    Finch.@finch_kernel function kernel_69f3cd7193f6487d8868efe42f44789e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v13 .= 0.0
        v13[] := v1[]
        v14 .= 0.0
        v14[] := v2[]
        v8 .= Inf
        v9 .= Inf
        for v25 = 1:v16
            let v26 = v0[v25]
                v8[v25] <<Finch.initwrite(Inf)>>= v26
                v9[v25] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v26 >= v13[]),(v26 < v14[])),v26,Inf)
            end
        end
        v10 .= Inf
        v11 .= Inf
        for v27 = 1:v16
            let v28 = v9[v27]
                v10[v27] <<Finch.initwrite(Inf)>>= v28
                if !isequal(v28,Inf)
                    for v29 = 1:v16
                        let v30 = v3[v29,v27]
                            if !isequal((v28 + v30),Inf)
                                v11[v29] <<min>>= (v28 + v30)
                            end
                        end
                    end
                end
            end
        end
        for v31 = 1:v16
            v0[v31] <<min>>= v11[v31]
        end
        v15 .= false
        for v32 = 1:v16
            v15[] |= ifelse(!isequal(v11[v32],Inf),!isequal(v0[v32],v8[v32]),false)
        end
        v12 .= false
        v12[] := v15[]
        return v10,v9,v4,v3,v5,v12,v6,v2,v1,v7,v0
    end
end)

# block kernel 11
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#96 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#97 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#78_prev#117 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#80 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#83 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#94 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#76 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#77 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_prev#110 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#78 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#118 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_reached#98 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #changed#109 :: FiberTensorFType(ElementLevelFType(fv=False)), ##lo#96_local#566 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#97_local#569 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##changed#109_local#572 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##D_bucket#78_prev#117, #D_bucket#78, #G_H#83, #G_L#80, #bucket#94, #changed#109, #delta#76, #hi#97, #lo#96, #start#77, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Scalar{false, Bool}(false)
        v17 = 1
    Finch.@finch_kernel function kernel_4c3792704e574eb290d70d177ba6473d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v14 .= 0.0
        v14[] := v1[]
        v15 .= 0.0
        v15[] := v2[]
        v9 .= Inf
        v10 .= Inf
        for v27 = 1:v17
            let v28 = v0[v27]
                v9[v27] <<Finch.initwrite(Inf)>>= v28
                v10[v27] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v28 >= v14[]),(v28 < v15[])),v28,Inf)
            end
        end
        v11 .= false
        for v29 = 1:v17
            let v30 = v10[v29]
                let v31 = v3[v29]
                    if !isequal(!isequal(v31,v30),false)
                        v11[v29] <<Finch.initwrite(false)>>= !isequal(v31,v30)
                    end
                end
            end
        end
        v12 .= Inf
        for v32 = 1:v17
            let v33 = v10[v32]
                let v34 = v11[v32]
                    if v34
                        v3[v32] := v33
                    end
                    if !isequal(v34,false)
                        if !isequal(v33,Inf)
                            for v35 = 1:v17
                                let v36 = v4[v35,v32]
                                    if !isequal((ifelse(v34,0,Inf) + v33 + v36),Inf)
                                        v12[v35] <<min>>= (ifelse(v34,0,Inf) + v33 + v36)
                                    end
                                end
                            end
                        end
                    end
                end
            end
        end
        for v37 = 1:v17
            v0[v37] <<min>>= v12[v37]
        end
        v16 .= false
        for v38 = 1:v17
            v16[] |= ifelse(!isequal(v12[v38],Inf),!isequal(v0[v38],v9[v38]),false)
        end
        v13 .= false
        v13[] := v16[]
        return v3,v10,v5,v4,v6,v13,v7,v2,v1,v8,v0
    end
end)

# block kernel 12
# arguments: #D_bucket#78 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#83 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#94 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#77 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#76 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#80 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#78_prev#119 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached_heavy#100 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #remaining#95 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#102 :: FiberTensorFType(ElementLevelFType(fv=False)), ##bucket#94_local#508 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64), ##start#77_local#511 :: LocalScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64), ##delta#76_local#514 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##remaining#95_local#517 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##D_bucket#78_prev#119, #D_bucket#78, #G_H#83, #G_L#80, #bucket#94, #condition#102, #delta#76, #start#77, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Scalar{Inf, Float64}(Inf)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_aa34a326340346e39deee44f8ad7519d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17)
        v11 .= 0
        v11[] := v3[]
        v12 .= Inf
        v12[] := v4[]
        v13 .= 0.0
        v13[] := v5[]
        v7 .= Inf
        v8 .= Inf
        for v23 = 1:v15
            let v24 = v0[v23]
                v7[v23] <<Finch.initwrite(Inf)>>= v24
                if !isequal(v24,Inf)
                    for v25 = 1:v17
                        let v26 = v1[v25,v23]
                            if !isequal((v24 + v26),Inf)
                                v8[v25] <<min>>= (v24 + v26)
                            end
                        end
                    end
                end
            end
        end
        for v27 = 1:v17
            v2[v27] <<min>>= v8[v27]
        end
        v11[] += 1
        v14 .= 0
        for v28 = 1:v17
            let v29 = v2[v28]
                v14[] += Finch.and((v29 >= (v12[] + (v11[] * v13[]))),!isequal(v29,Inf))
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
# arguments: #start#77 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#94 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#76 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#78_prev#119 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#78 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#83 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#80 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#96 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#97 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #changed#109 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#78_prev#119, #D_bucket#78, #G_H#83, #G_L#80, #bucket#94, #changed#109, #delta#76, #hi#97, #lo#96, #start#77, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_beb5c1b47c204d2db1573b35c6d26020(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v8[] := (v0[] + (v1[] * v2[]))
        v9[] := (v0[] + ((v1[] + 1) * v2[]))
        v10[] := true
        return v3,v4,v5,v6,v1,v10,v2,v9,v8,v0,v7
    end
end)

# block kernel 14
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#96 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#97 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#80 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#78_prev#119 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#83 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#94 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#76 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#77 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_prev#110 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#78 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#78_prev#117 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#98 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #changed#109 :: FiberTensorFType(ElementLevelFType(fv=False)), ##lo#96_local#649 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#97_local#652 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##changed#109_local#655 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##D_bucket#78_prev#117, ##D_bucket#78_prev#119, #D_bucket#78, #G_H#83, #G_L#80, #bucket#94, #changed#109, #delta#76, #hi#97, #lo#96, #start#77, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Scalar{false, Bool}(false)
        v17 = 1
    Finch.@finch_kernel function kernel_35e5259111474cc5a73bc3fcc1fa1004(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v14 .= 0.0
        v14[] := v1[]
        v15 .= 0.0
        v15[] := v2[]
        v9 .= Inf
        v10 .= Inf
        for v27 = 1:v17
            let v28 = v0[v27]
                v9[v27] <<Finch.initwrite(Inf)>>= v28
                v10[v27] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v28 >= v14[]),(v28 < v15[])),v28,Inf)
            end
        end
        v11 .= Inf
        v12 .= Inf
        for v29 = 1:v17
            let v30 = v10[v29]
                v11[v29] <<Finch.initwrite(Inf)>>= v30
                if !isequal(v30,Inf)
                    for v31 = 1:v17
                        let v32 = v3[v31,v29]
                            if !isequal((v30 + v32),Inf)
                                v12[v31] <<min>>= (v30 + v32)
                            end
                        end
                    end
                end
            end
        end
        for v33 = 1:v17
            v0[v33] <<min>>= v12[v33]
        end
        v16 .= false
        for v34 = 1:v17
            v16[] |= ifelse(!isequal(v12[v34],Inf),!isequal(v0[v34],v9[v34]),false)
        end
        v13 .= false
        v13[] := v16[]
        return v11,v4,v10,v5,v3,v6,v13,v7,v2,v1,v8,v0
    end
end)

# block kernel 15
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#96 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#97 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#78_prev#117 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#80 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#78_prev#119 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#83 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#94 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#76 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#77 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_prev#110 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#78 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#118 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_reached#98 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #changed#109 :: FiberTensorFType(ElementLevelFType(fv=False)), ##lo#96_local#758 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#97_local#761 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##changed#109_local#764 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##D_bucket#78_prev#117, ##D_bucket#78_prev#119, #D_bucket#78, #G_H#83, #G_L#80, #bucket#94, #changed#109, #delta#76, #hi#97, #lo#96, #start#77, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Scalar{0.0, Float64}(0.0)
        v17 = Finch.Scalar{false, Bool}(false)
        v18 = 1
    Finch.@finch_kernel function kernel_f3affba29e9a46a89c37c78018f29a2f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v15 .= 0.0
        v15[] := v1[]
        v16 .= 0.0
        v16[] := v2[]
        v10 .= Inf
        v11 .= Inf
        for v29 = 1:v18
            let v30 = v0[v29]
                v10[v29] <<Finch.initwrite(Inf)>>= v30
                v11[v29] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v30 >= v15[]),(v30 < v16[])),v30,Inf)
            end
        end
        v12 .= false
        for v31 = 1:v18
            let v32 = v11[v31]
                let v33 = v3[v31]
                    if !isequal(!isequal(v33,v32),false)
                        v12[v31] <<Finch.initwrite(false)>>= !isequal(v33,v32)
                    end
                end
            end
        end
        v13 .= Inf
        for v34 = 1:v18
            let v35 = v11[v34]
                let v36 = v12[v34]
                    if v36
                        v3[v34] := v35
                    end
                    if !isequal(v36,false)
                        if !isequal(v35,Inf)
                            for v37 = 1:v18
                                let v38 = v4[v37,v34]
                                    if !isequal((ifelse(v36,0,Inf) + v35 + v38),Inf)
                                        v13[v37] <<min>>= (ifelse(v36,0,Inf) + v35 + v38)
                                    end
                                end
                            end
                        end
                    end
                end
            end
        end
        for v39 = 1:v18
            v0[v39] <<min>>= v13[v39]
        end
        v17 .= false
        for v40 = 1:v18
            v17[] |= ifelse(!isequal(v13[v40],Inf),!isequal(v0[v40],v10[v40]),false)
        end
        v14 .= false
        v14[] := v17[]
        return v3,v5,v11,v6,v4,v7,v14,v8,v2,v1,v9,v0
    end
end)

# block kernel 16
# arguments: ##D_bucket#78_prev#119 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#78 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#83 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#94 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#77 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#76 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#80 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#120 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_reached_heavy#100 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #remaining#95 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#102 :: FiberTensorFType(ElementLevelFType(fv=False)), ##bucket#94_local#697 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64), ##start#77_local#700 :: LocalScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64), ##delta#76_local#703 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##remaining#95_local#706 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##D_bucket#78_prev#119, #D_bucket#78, #G_H#83, #G_L#80, #bucket#94, #condition#102, #delta#76, #start#77, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Scalar{Inf, Float64}(Inf)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_02b90a38c73d4dbab03bbebae372b33a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v19)
        v12 .= 0
        v12[] := v4[]
        v13 .= Inf
        v13[] := v5[]
        v14 .= 0.0
        v14[] := v6[]
        v8 .= false
        for v25 = 1:v16
            let v26 = v1[v25]
                let v27 = v0[v25]
                    if !isequal(!isequal(v27,v26),false)
                        v8[v25] <<Finch.initwrite(false)>>= !isequal(v27,v26)
                    end
                end
            end
        end
        v9 .= Inf
        for v28 = 1:v16
            let v29 = v1[v28]
                let v30 = v8[v28]
                    if v30
                        v0[v28] := v29
                    end
                    if !isequal(v30,false)
                        if !isequal(v29,Inf)
                            for v31 = 1:v19
                                let v32 = v2[v31,v28]
                                    if !isequal((ifelse(v30,0,Inf) + v29 + v32),Inf)
                                        v9[v31] <<min>>= (ifelse(v30,0,Inf) + v29 + v32)
                                    end
                                end
                            end
                        end
                    end
                end
            end
        end
        for v33 = 1:v19
            v3[v33] <<min>>= v9[v33]
        end
        v12[] += 1
        v15 .= 0
        for v34 = 1:v19
            let v35 = v3[v34]
                v15[] += Finch.and((v35 >= (v13[] + (v12[] * v14[]))),!isequal(v35,Inf))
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
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#112 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #changed#112, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_7304a23e5bd540fc9f929724f222c6c3(v0,v1,v2)
        v2[] := true
        return v2,v0,v1
    end
end)

# block kernel 18
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#121 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #changed#112 :: FiberTensorFType(ElementLevelFType(fv=False)), ##changed#112_local#787 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: #D_prev#121, #changed#112, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = 1
    Finch.@finch_kernel function kernel_d7456d62daf344e3af8fca32b169358c(v0,v1,v2,v3,v4,v5,v6)
        v2 .= Inf
        v3 .= Inf
        for v11 = 1:v6
            let v12 = v0[v11]
                v2[v11] <<Finch.initwrite(Inf)>>= v12
                if !isequal(v12,Inf)
                    for v13 = 1:v6
                        let v14 = v1[v13,v11]
                            if !isequal((v12 + v14),Inf)
                                v3[v13] <<min>>= (v12 + v14)
                            end
                        end
                    end
                end
            end
        end
        for v15 = 1:v6
            v0[v15] <<min>>= v3[v15]
        end
        v5 .= false
        for v16 = 1:v6
            v5[] |= ifelse(!isequal(v3[v16],Inf),!isequal(v0[v16],v2[v16]),false)
        end
        v4 .= false
        v4[] := v5[]
        return v2,v4,v0,v3,v1
    end
end)

# block kernel 19
# arguments: D_new :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#121 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#122 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #changed#112 :: FiberTensorFType(ElementLevelFType(fv=False)), ##changed#112_local#814 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: #D_prev#121, #changed#112, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = 1
    Finch.@finch_kernel function kernel_fb1bd019196c4052bfb4809626b548c1(v0,v1,v2,v3,v4,v5,v6,v7)
        v4 .= false
        for v13 = 1:v7
            let v14 = v2[v13]
                let v15 = v1[v13]
                    let v16 = v0[v13]
                        if !isequal(ifelse(!isequal(v16,Inf),!isequal(v15,v14),false),false)
                            v4[v13] <<Finch.initwrite(false)>>= ifelse(!isequal(v16,Inf),!isequal(v15,v14),false)
                        end
                    end
                end
            end
        end
        v0 .= Inf
        for v17 = 1:v7
            let v18 = v2[v17]
                let v19 = v4[v17]
                    if v19
                        v1[v17] := v18
                    end
                    if !isequal(v19,false)
                        if !isequal(v18,Inf)
                            for v20 = 1:v7
                                let v21 = v3[v20,v17]
                                    if !isequal((ifelse(v19,0,Inf) + v18 + v21),Inf)
                                        v0[v20] <<min>>= (ifelse(v19,0,Inf) + v18 + v21)
                                    end
                                end
                            end
                        end
                    end
                end
            end
        end
        for v22 = 1:v7
            v2[v22] <<min>>= v0[v22]
        end
        v6 .= false
        for v23 = 1:v7
            v6[] |= ifelse(!isequal(v0[v23],Inf),!isequal(v2[v23],v1[v23]),false)
        end
        v5 .= false
        v5[] := v6[]
        return v1,v5,v2,v0,v3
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
glam_alloc_8(d1) = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), d1)), d1, Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, d1), Finch.PlusOneVector(Int64[])))
const GLAM_POOL_8 = glam_pool(typeof(glam_alloc_8(1)))
glam_alloc_9(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), 0)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_9 = glam_pool(typeof(glam_alloc_9(1, 1)))

function sssp(G, source)
    local nG0, D, _ok_104, _condition_105, __ok_104_local_148, _delta_76, _start_77, __start_77_local_163, _init_arg_79, _D_bucket_78, _ok_86, _condition_103, __delta_76_local_195, __ok_86_local_198, _bucket_87, _remaining_88, _condition_93, _lo_89, _hi_90, _changed_106, _D_prev_107, _D_reached_91, __lo_89_local_306, __hi_90_local_309, __changed_106_local_312, __D_bucket_78_prev_115, _active_116, __lo_89_local_387, __hi_90_local_390, __changed_106_local_393, __bucket_87_local_333, __start_77_local_336, __delta_76_local_339, __remaining_88_local_342, _G_L_80, _G_H_83, _bucket_94, _remaining_95, _condition_102, __delta_76_local_250, _lo_96, _hi_97, _changed_109, _D_prev_110, __D_bucket_78_prev_117, _D_reached_98, __lo_96_local_464, __hi_97_local_467, __changed_109_local_470, _active_118, __lo_96_local_566, __hi_97_local_569, __changed_109_local_572, __D_bucket_78_prev_119, _D_reached_heavy_100, __bucket_94_local_508, __start_77_local_511, __delta_76_local_514, __remaining_95_local_517, __lo_96_local_649, __hi_97_local_652, __changed_109_local_655, __lo_96_local_758, __hi_97_local_761, __changed_109_local_764, _active_120, __bucket_94_local_697, __start_77_local_700, __delta_76_local_703, __remaining_95_local_706, _changed_112, _D_prev_121, D_new, __changed_112_local_787, _active_122, __changed_112_local_814
    glam_args = (G, source, )
    nG0 = glam_size(G, 0)
    D = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(nG0[]))), Int(nG0[])))
    nG0 = glam_release!(nG0, glam_args)
    _ok_104 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _condition_105 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    __ok_104_local_148 = Finch.Scalar{true, Bool}(true)
    (_condition_105, D, G, ) = kernel_9e2f04885952477aa9edd7afe6381664(D, source, G, _ok_104, _condition_105, __ok_104_local_148, finch_size(G, 0), finch_size(G, 1))
    __ok_104_local_148 = glam_release!(__ok_104_local_148, glam_args)
    _ok_104 = glam_release!(_ok_104, glam_args)
    if _condition_105[]
        _condition_105 = glam_release!(_condition_105, glam_args)
        _delta_76 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        _start_77 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        __start_77_local_163 = Finch.Scalar{Inf, Float64}(Inf)
        (_delta_76, _start_77, D, G, ) = kernel_56893c05ace64d0cb10a4a0e44fb265c(D, G, _delta_76, _start_77, __start_77_local_163, finch_size(D, 0))
        __start_77_local_163 = glam_release!(__start_77_local_163, glam_args)
        _init_arg_79 = glam_size(D, 0)
        _D_bucket_78 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_79[]))), Int(_init_arg_79[])))
        _init_arg_79 = glam_release!(_init_arg_79, glam_args)
        _ok_86 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        _condition_103 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        __delta_76_local_195 = Finch.Scalar{0.0, Float64}(0.0)
        __ok_86_local_198 = Finch.Scalar{true, Bool}(true)
        (_D_bucket_78, _condition_103, _delta_76, _start_77, D, G, ) = kernel_0f81662fae6c4cd48ca81854f99c6cb4(G, _delta_76, _D_bucket_78, _start_77, D, _ok_86, _condition_103, __delta_76_local_195, __ok_86_local_198, finch_size(G, 0), finch_size(G, 1))
        __delta_76_local_195 = glam_release!(__delta_76_local_195, glam_args)
        __ok_86_local_198 = glam_release!(__ok_86_local_198, glam_args)
        _ok_86 = glam_release!(_ok_86, glam_args)
        if _condition_103[]
            _condition_103 = glam_release!(_condition_103, glam_args)
            _bucket_87 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _remaining_88 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _condition_93 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (_bucket_87, _condition_93, _delta_76, _start_77, D, G, ) = kernel_8ec8cb32645e4cd28cef652ae569ead5(_delta_76, _start_77, D, G, _bucket_87, _remaining_88, _condition_93)
            _D_bucket_78 = glam_release!(_D_bucket_78, glam_args)
            _remaining_88 = glam_release!(_remaining_88, glam_args)
            while _condition_93[]
                _condition_93 = glam_release!(_condition_93, glam_args)
                _lo_89 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _hi_90 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _changed_106 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (_bucket_87, _changed_106, _delta_76, _hi_90, _lo_89, _start_77, D, G, ) = kernel_f08c1a23cb084ebe9c17ed72cdeaed39(_start_77, _bucket_87, _delta_76, D, G, _lo_89, _hi_90, _changed_106)
                while _changed_106[]
                    _changed_106 = glam_release!(_changed_106, glam_args)
                    _D_prev_107 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                    _D_bucket_78 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                    _D_reached_91 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), ))
                    _changed_106 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __lo_89_local_306 = Finch.Scalar{0.0, Float64}(0.0)
                    __hi_90_local_309 = Finch.Scalar{0.0, Float64}(0.0)
                    __changed_106_local_312 = Finch.Scalar{false, Bool}(false)
                    (__D_bucket_78_prev_115, _bucket_87, _changed_106, _delta_76, _hi_90, _lo_89, _start_77, D, G, ) = kernel_a02b5f2f894347c8b061b20976b04596(D, _lo_89, _hi_90, G, _bucket_87, _delta_76, _start_77, _D_prev_107, _D_bucket_78, _D_reached_91, _changed_106, __lo_89_local_306, __hi_90_local_309, __changed_106_local_312, finch_size(D, 0))
                    __changed_106_local_312 = glam_release!(__changed_106_local_312, glam_args)
                    __hi_90_local_309 = glam_release!(__hi_90_local_309, glam_args)
                    __lo_89_local_306 = glam_release!(__lo_89_local_306, glam_args)
                    _D_prev_107 = glam_release!(_D_prev_107, glam_args)
                    _D_reached_91 = glam_release!(_D_reached_91, glam_args)
                    while _changed_106[]
                        _changed_106 = glam_release!(_changed_106, glam_args)
                        _D_prev_107 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                        _D_bucket_78 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                        _active_116 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(D, 0), ))
                        _D_reached_91 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), ))
                        _changed_106 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __lo_89_local_387 = Finch.Scalar{0.0, Float64}(0.0)
                        __hi_90_local_390 = Finch.Scalar{0.0, Float64}(0.0)
                        __changed_106_local_393 = Finch.Scalar{false, Bool}(false)
                        (__D_bucket_78_prev_115, _bucket_87, _changed_106, _delta_76, _hi_90, _lo_89, _start_77, D, G, ) = kernel_c48df4663d844c50993dfb638bf470a4(D, _lo_89, _hi_90, __D_bucket_78_prev_115, G, _bucket_87, _delta_76, _start_77, _D_prev_107, _D_bucket_78, _active_116, _D_reached_91, _changed_106, __lo_89_local_387, __hi_90_local_390, __changed_106_local_393, finch_size(D, 0))
                        __changed_106_local_393 = glam_release!(__changed_106_local_393, glam_args)
                        __hi_90_local_390 = glam_release!(__hi_90_local_390, glam_args)
                        __lo_89_local_387 = glam_release!(__lo_89_local_387, glam_args)
                        _D_bucket_78 = glam_release!(_D_bucket_78, glam_args)
                        _D_prev_107 = glam_release!(_D_prev_107, glam_args)
                        _D_reached_91 = glam_release!(_D_reached_91, glam_args)
                        _active_116 = glam_release!(_active_116, glam_args)
                    end
                    _changed_106 = glam_release!(_changed_106, glam_args)
                    break
                end
                _changed_106 = glam_release!(_changed_106, glam_args)
                _remaining_88 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                _condition_93 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                __bucket_87_local_333 = Finch.Scalar{0, Int64}(0)
                __start_77_local_336 = Finch.Scalar{Inf, Float64}(Inf)
                __delta_76_local_339 = Finch.Scalar{0.0, Float64}(0.0)
                __remaining_88_local_342 = Finch.Scalar{0, Int64}(0)
                (_bucket_87, _condition_93, _delta_76, _start_77, D, G, ) = kernel_ffb282b0291f4f7096dec437f104d612(_bucket_87, D, _start_77, _delta_76, G, _remaining_88, _condition_93, __bucket_87_local_333, __start_77_local_336, __delta_76_local_339, __remaining_88_local_342, finch_size(D, 0))
                __bucket_87_local_333 = glam_release!(__bucket_87_local_333, glam_args)
                __delta_76_local_339 = glam_release!(__delta_76_local_339, glam_args)
                __remaining_88_local_342 = glam_release!(__remaining_88_local_342, glam_args)
                __start_77_local_336 = glam_release!(__start_77_local_336, glam_args)
                _hi_90 = glam_release!(_hi_90, glam_args)
                _lo_89 = glam_release!(_lo_89, glam_args)
                _remaining_88 = glam_release!(_remaining_88, glam_args)
            end
            _condition_93 = glam_release!(_condition_93, glam_args)
            _bucket_87 = glam_release!(_bucket_87, glam_args)
            _delta_76 = glam_release!(_delta_76, glam_args)
            _start_77 = glam_release!(_start_77, glam_args)
        else
            _condition_103 = glam_release!(_condition_103, glam_args)
            _G_L_80 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(G, 0), finch_size(G, 1), ))
            _G_H_83 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(G, 0), finch_size(G, 1), ))
            _bucket_94 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _remaining_95 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _condition_102 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            __delta_76_local_250 = Finch.Scalar{0.0, Float64}(0.0)
            (_D_bucket_78, _G_H_83, _G_L_80, _bucket_94, _condition_102, _delta_76, _start_77, D, ) = kernel_e3f05dd1d6894db3a3713f2397614c01(_delta_76, G, _D_bucket_78, _start_77, D, _G_L_80, _G_H_83, _bucket_94, _remaining_95, _condition_102, __delta_76_local_250, finch_size(G, 0), finch_size(G, 1))
            __delta_76_local_250 = glam_release!(__delta_76_local_250, glam_args)
            _remaining_95 = glam_release!(_remaining_95, glam_args)
            while _condition_102[]
                _condition_102 = glam_release!(_condition_102, glam_args)
                _lo_96 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _hi_97 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _changed_109 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (_D_bucket_78, _G_H_83, _G_L_80, _bucket_94, _changed_109, _delta_76, _hi_97, _lo_96, _start_77, D, ) = kernel_35e48234ca834c83b9e708ed920388dc(_start_77, _bucket_94, _delta_76, _D_bucket_78, _G_H_83, _G_L_80, D, _lo_96, _hi_97, _changed_109)
                while _changed_109[]
                    _changed_109 = glam_release!(_changed_109, glam_args)
                    _D_bucket_78 = glam_release!(_D_bucket_78, glam_args)
                    _D_prev_110 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                    _D_bucket_78 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                    __D_bucket_78_prev_117 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                    _D_reached_98 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), ))
                    _changed_109 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __lo_96_local_464 = Finch.Scalar{0.0, Float64}(0.0)
                    __hi_97_local_467 = Finch.Scalar{0.0, Float64}(0.0)
                    __changed_109_local_470 = Finch.Scalar{false, Bool}(false)
                    (__D_bucket_78_prev_117, _D_bucket_78, _G_H_83, _G_L_80, _bucket_94, _changed_109, _delta_76, _hi_97, _lo_96, _start_77, D, ) = kernel_69f3cd7193f6487d8868efe42f44789e(D, _lo_96, _hi_97, _G_L_80, _G_H_83, _bucket_94, _delta_76, _start_77, _D_prev_110, _D_bucket_78, __D_bucket_78_prev_117, _D_reached_98, _changed_109, __lo_96_local_464, __hi_97_local_467, __changed_109_local_470, finch_size(D, 0))
                    __changed_109_local_470 = glam_release!(__changed_109_local_470, glam_args)
                    __hi_97_local_467 = glam_release!(__hi_97_local_467, glam_args)
                    __lo_96_local_464 = glam_release!(__lo_96_local_464, glam_args)
                    _D_prev_110 = glam_release!(_D_prev_110, glam_args)
                    _D_reached_98 = glam_release!(_D_reached_98, glam_args)
                    while _changed_109[]
                        _changed_109 = glam_release!(_changed_109, glam_args)
                        _D_bucket_78 = glam_release!(_D_bucket_78, glam_args)
                        _D_prev_110 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                        _D_bucket_78 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                        _active_118 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(D, 0), ))
                        _D_reached_98 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), ))
                        _changed_109 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __lo_96_local_566 = Finch.Scalar{0.0, Float64}(0.0)
                        __hi_97_local_569 = Finch.Scalar{0.0, Float64}(0.0)
                        __changed_109_local_572 = Finch.Scalar{false, Bool}(false)
                        (__D_bucket_78_prev_117, _D_bucket_78, _G_H_83, _G_L_80, _bucket_94, _changed_109, _delta_76, _hi_97, _lo_96, _start_77, D, ) = kernel_4c3792704e574eb290d70d177ba6473d(D, _lo_96, _hi_97, __D_bucket_78_prev_117, _G_L_80, _G_H_83, _bucket_94, _delta_76, _start_77, _D_prev_110, _D_bucket_78, _active_118, _D_reached_98, _changed_109, __lo_96_local_566, __hi_97_local_569, __changed_109_local_572, finch_size(D, 0))
                        __changed_109_local_572 = glam_release!(__changed_109_local_572, glam_args)
                        __hi_97_local_569 = glam_release!(__hi_97_local_569, glam_args)
                        __lo_96_local_566 = glam_release!(__lo_96_local_566, glam_args)
                        _D_prev_110 = glam_release!(_D_prev_110, glam_args)
                        _D_reached_98 = glam_release!(_D_reached_98, glam_args)
                        _active_118 = glam_release!(_active_118, glam_args)
                    end
                    _changed_109 = glam_release!(_changed_109, glam_args)
                    break
                end
                _changed_109 = glam_release!(_changed_109, glam_args)
                __D_bucket_78_prev_119 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_78, 0), ))
                _D_reached_heavy_100 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_H_83, 1), ))
                _remaining_95 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                _condition_102 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                __bucket_94_local_508 = Finch.Scalar{0, Int64}(0)
                __start_77_local_511 = Finch.Scalar{Inf, Float64}(Inf)
                __delta_76_local_514 = Finch.Scalar{0.0, Float64}(0.0)
                __remaining_95_local_517 = Finch.Scalar{0, Int64}(0)
                (__D_bucket_78_prev_119, _D_bucket_78, _G_H_83, _G_L_80, _bucket_94, _condition_102, _delta_76, _start_77, D, ) = kernel_aa34a326340346e39deee44f8ad7519d(_D_bucket_78, _G_H_83, D, _bucket_94, _start_77, _delta_76, _G_L_80, __D_bucket_78_prev_119, _D_reached_heavy_100, _remaining_95, _condition_102, __bucket_94_local_508, __start_77_local_511, __delta_76_local_514, __remaining_95_local_517, finch_size(_D_bucket_78, 0), finch_size(_G_H_83, 1))
                __bucket_94_local_508 = glam_release!(__bucket_94_local_508, glam_args)
                __delta_76_local_514 = glam_release!(__delta_76_local_514, glam_args)
                __remaining_95_local_517 = glam_release!(__remaining_95_local_517, glam_args)
                __start_77_local_511 = glam_release!(__start_77_local_511, glam_args)
                _D_reached_heavy_100 = glam_release!(_D_reached_heavy_100, glam_args)
                _hi_97 = glam_release!(_hi_97, glam_args)
                _lo_96 = glam_release!(_lo_96, glam_args)
                _remaining_95 = glam_release!(_remaining_95, glam_args)
                while _condition_102[]
                    _condition_102 = glam_release!(_condition_102, glam_args)
                    _lo_96 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _hi_97 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _changed_109 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__D_bucket_78_prev_119, _D_bucket_78, _G_H_83, _G_L_80, _bucket_94, _changed_109, _delta_76, _hi_97, _lo_96, _start_77, D, ) = kernel_beb5c1b47c204d2db1573b35c6d26020(_start_77, _bucket_94, _delta_76, __D_bucket_78_prev_119, _D_bucket_78, _G_H_83, _G_L_80, D, _lo_96, _hi_97, _changed_109)
                    while _changed_109[]
                        _changed_109 = glam_release!(_changed_109, glam_args)
                        _D_bucket_78 = glam_release!(_D_bucket_78, glam_args)
                        _D_prev_110 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                        _D_bucket_78 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                        __D_bucket_78_prev_117 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                        _D_reached_98 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), ))
                        _changed_109 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __lo_96_local_649 = Finch.Scalar{0.0, Float64}(0.0)
                        __hi_97_local_652 = Finch.Scalar{0.0, Float64}(0.0)
                        __changed_109_local_655 = Finch.Scalar{false, Bool}(false)
                        (__D_bucket_78_prev_117, __D_bucket_78_prev_119, _D_bucket_78, _G_H_83, _G_L_80, _bucket_94, _changed_109, _delta_76, _hi_97, _lo_96, _start_77, D, ) = kernel_35e5259111474cc5a73bc3fcc1fa1004(D, _lo_96, _hi_97, _G_L_80, __D_bucket_78_prev_119, _G_H_83, _bucket_94, _delta_76, _start_77, _D_prev_110, _D_bucket_78, __D_bucket_78_prev_117, _D_reached_98, _changed_109, __lo_96_local_649, __hi_97_local_652, __changed_109_local_655, finch_size(D, 0))
                        __changed_109_local_655 = glam_release!(__changed_109_local_655, glam_args)
                        __hi_97_local_652 = glam_release!(__hi_97_local_652, glam_args)
                        __lo_96_local_649 = glam_release!(__lo_96_local_649, glam_args)
                        _D_prev_110 = glam_release!(_D_prev_110, glam_args)
                        _D_reached_98 = glam_release!(_D_reached_98, glam_args)
                        while _changed_109[]
                            _changed_109 = glam_release!(_changed_109, glam_args)
                            _D_bucket_78 = glam_release!(_D_bucket_78, glam_args)
                            _D_prev_110 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                            _D_bucket_78 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                            _active_118 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(D, 0), ))
                            _D_reached_98 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), ))
                            _changed_109 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            __lo_96_local_758 = Finch.Scalar{0.0, Float64}(0.0)
                            __hi_97_local_761 = Finch.Scalar{0.0, Float64}(0.0)
                            __changed_109_local_764 = Finch.Scalar{false, Bool}(false)
                            (__D_bucket_78_prev_117, __D_bucket_78_prev_119, _D_bucket_78, _G_H_83, _G_L_80, _bucket_94, _changed_109, _delta_76, _hi_97, _lo_96, _start_77, D, ) = kernel_f3affba29e9a46a89c37c78018f29a2f(D, _lo_96, _hi_97, __D_bucket_78_prev_117, _G_L_80, __D_bucket_78_prev_119, _G_H_83, _bucket_94, _delta_76, _start_77, _D_prev_110, _D_bucket_78, _active_118, _D_reached_98, _changed_109, __lo_96_local_758, __hi_97_local_761, __changed_109_local_764, finch_size(D, 0))
                            __changed_109_local_764 = glam_release!(__changed_109_local_764, glam_args)
                            __hi_97_local_761 = glam_release!(__hi_97_local_761, glam_args)
                            __lo_96_local_758 = glam_release!(__lo_96_local_758, glam_args)
                            _D_prev_110 = glam_release!(_D_prev_110, glam_args)
                            _D_reached_98 = glam_release!(_D_reached_98, glam_args)
                            _active_118 = glam_release!(_active_118, glam_args)
                        end
                        _changed_109 = glam_release!(_changed_109, glam_args)
                        break
                    end
                    _changed_109 = glam_release!(_changed_109, glam_args)
                    _active_120 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(__D_bucket_78_prev_119, 0), ))
                    _D_reached_heavy_100 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_H_83, 1), ))
                    _remaining_95 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    _condition_102 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __bucket_94_local_697 = Finch.Scalar{0, Int64}(0)
                    __start_77_local_700 = Finch.Scalar{Inf, Float64}(Inf)
                    __delta_76_local_703 = Finch.Scalar{0.0, Float64}(0.0)
                    __remaining_95_local_706 = Finch.Scalar{0, Int64}(0)
                    (__D_bucket_78_prev_119, _D_bucket_78, _G_H_83, _G_L_80, _bucket_94, _condition_102, _delta_76, _start_77, D, ) = kernel_02b90a38c73d4dbab03bbebae372b33a(__D_bucket_78_prev_119, _D_bucket_78, _G_H_83, D, _bucket_94, _start_77, _delta_76, _G_L_80, _active_120, _D_reached_heavy_100, _remaining_95, _condition_102, __bucket_94_local_697, __start_77_local_700, __delta_76_local_703, __remaining_95_local_706, finch_size(__D_bucket_78_prev_119, 0), finch_size(_G_H_83, 1))
                    __bucket_94_local_697 = glam_release!(__bucket_94_local_697, glam_args)
                    __delta_76_local_703 = glam_release!(__delta_76_local_703, glam_args)
                    __remaining_95_local_706 = glam_release!(__remaining_95_local_706, glam_args)
                    __start_77_local_700 = glam_release!(__start_77_local_700, glam_args)
                    _D_reached_heavy_100 = glam_release!(_D_reached_heavy_100, glam_args)
                    _active_120 = glam_release!(_active_120, glam_args)
                    _hi_97 = glam_release!(_hi_97, glam_args)
                    _lo_96 = glam_release!(_lo_96, glam_args)
                    _remaining_95 = glam_release!(_remaining_95, glam_args)
                end
                _condition_102 = glam_release!(_condition_102, glam_args)
                break
            end
            _condition_102 = glam_release!(_condition_102, glam_args)
            _D_bucket_78 = glam_release!(_D_bucket_78, glam_args)
            _G_H_83 = glam_release!(_G_H_83, glam_args)
            _G_L_80 = glam_release!(_G_L_80, glam_args)
            _bucket_94 = glam_release!(_bucket_94, glam_args)
            _delta_76 = glam_release!(_delta_76, glam_args)
            _start_77 = glam_release!(_start_77, glam_args)
        end
    else
        _condition_105 = glam_release!(_condition_105, glam_args)
        _changed_112 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (_changed_112, D, G, ) = kernel_7304a23e5bd540fc9f929724f222c6c3(D, G, _changed_112)
        while _changed_112[]
            _changed_112 = glam_release!(_changed_112, glam_args)
            _D_prev_121 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
            D_new = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), ))
            _changed_112 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            __changed_112_local_787 = Finch.Scalar{false, Bool}(false)
            (_D_prev_121, _changed_112, D, D_new, G, ) = kernel_d7456d62daf344e3af8fca32b169358c(D, G, _D_prev_121, D_new, _changed_112, __changed_112_local_787, finch_size(D, 0))
            __changed_112_local_787 = glam_release!(__changed_112_local_787, glam_args)
            while _changed_112[]
                _changed_112 = glam_release!(_changed_112, glam_args)
                _active_122 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(D_new, 0), ))
                _changed_112 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                __changed_112_local_814 = Finch.Scalar{false, Bool}(false)
                (_D_prev_121, _changed_112, D, D_new, G, ) = kernel_fb1bd019196c4052bfb4809626b548c1(D_new, _D_prev_121, D, G, _active_122, _changed_112, __changed_112_local_814, finch_size(D_new, 0))
                __changed_112_local_814 = glam_release!(__changed_112_local_814, glam_args)
                _active_122 = glam_release!(_active_122, glam_args)
            end
            _changed_112 = glam_release!(_changed_112, glam_args)
            break
        end
        _changed_112 = glam_release!(_changed_112, glam_args)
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
