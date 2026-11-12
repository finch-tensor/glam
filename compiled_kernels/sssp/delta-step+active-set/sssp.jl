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
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), source :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #ok#13164 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#13165 :: FiberTensorFType(ElementLevelFType(fv=False)), ##ok#13164_local#13208 :: LocalScalarFType(_fill_value=StaticFill(np.True_), _element_type=finch.bool)
# produces: #condition#13165, D, G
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
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#13136 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13137 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##start#13137_local#13223 :: LocalScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: #delta#13136, #start#13137, D, G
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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#13136 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#13138 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #start#13137 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #ok#13146 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#13163 :: FiberTensorFType(ElementLevelFType(fv=False)), ##delta#13136_local#13255 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##ok#13146_local#13258 :: LocalScalarFType(_fill_value=StaticFill(np.True_), _element_type=finch.bool)
# produces: #D_bucket#13138, #condition#13163, #delta#13136, #start#13137, D, G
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
# arguments: #delta#13136 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13137 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#13147 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#13148 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#13153 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #bucket#13147, #condition#13153, #delta#13136, #start#13137, D, G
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
# arguments: #start#13137 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#13147 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13136 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#13149 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13150 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #changed#13166 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #bucket#13147, #changed#13166, #delta#13136, #hi#13150, #lo#13149, #start#13137, D, G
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
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#13149 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13150 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#13147 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13136 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13137 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_prev#13167 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#13138 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13151 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #changed#13166 :: FiberTensorFType(ElementLevelFType(fv=False)), ##lo#13149_local#13366 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#13150_local#13369 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##changed#13166_local#13372 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##D_bucket#13138_prev#13175, #bucket#13147, #changed#13166, #delta#13136, #hi#13150, #lo#13149, #start#13137, D, G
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
    Finch.@finch_kernel function kernel_77742b4d638f4bd18d7b9fe170c1d089(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#13149 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13150 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#13138_prev#13175 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#13147 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13136 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13137 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_prev#13167 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#13138 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13176 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_reached#13151 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #changed#13166 :: FiberTensorFType(ElementLevelFType(fv=False)), ##lo#13149_local#13447 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#13150_local#13450 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##changed#13166_local#13453 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##D_bucket#13138_prev#13175, #bucket#13147, #changed#13166, #delta#13136, #hi#13150, #lo#13149, #start#13137, D, G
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
    Finch.@finch_kernel function kernel_d10e3f2999634a6b8805fe8c8c4d9fac(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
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
# arguments: #bucket#13147 :: FiberTensorFType(ElementLevelFType(fv=0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #start#13137 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#13136 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #remaining#13148 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#13153 :: FiberTensorFType(ElementLevelFType(fv=False)), ##bucket#13147_local#13393 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64), ##start#13137_local#13396 :: LocalScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64), ##delta#13136_local#13399 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##remaining#13148_local#13402 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: #bucket#13147, #condition#13153, #delta#13136, #start#13137, D, G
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

# block kernel 8
# arguments: #delta#13136 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#13138 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #start#13137 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#13140 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#13143 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#13154 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#13155 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#13162 :: FiberTensorFType(ElementLevelFType(fv=False)), ##delta#13136_local#13310 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: #D_bucket#13138, #G_H#13143, #G_L#13140, #bucket#13154, #condition#13162, #delta#13136, #start#13137, D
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

# block kernel 9
# arguments: #start#13137 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#13154 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13136 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#13138 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13143 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13140 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#13156 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13157 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #changed#13169 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#13138, #G_H#13143, #G_L#13140, #bucket#13154, #changed#13169, #delta#13136, #hi#13157, #lo#13156, #start#13137, D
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

# block kernel 10
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#13156 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13157 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#13140 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#13143 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#13154 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13136 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13137 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_prev#13170 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#13138 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13138_prev#13177 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13158 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #changed#13169 :: FiberTensorFType(ElementLevelFType(fv=False)), ##lo#13156_local#13524 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#13157_local#13527 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##changed#13169_local#13530 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##D_bucket#13138_prev#13177, #D_bucket#13138, #G_H#13143, #G_L#13140, #bucket#13154, #changed#13169, #delta#13136, #hi#13157, #lo#13156, #start#13137, D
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
    Finch.@finch_kernel function kernel_3e70d3950991486f879de8539f90d45e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#13156 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13157 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#13138_prev#13177 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#13140 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#13143 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#13154 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13136 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13137 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_prev#13170 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#13138 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13178 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_reached#13158 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #changed#13169 :: FiberTensorFType(ElementLevelFType(fv=False)), ##lo#13156_local#13626 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#13157_local#13629 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##changed#13169_local#13632 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##D_bucket#13138_prev#13177, #D_bucket#13138, #G_H#13143, #G_L#13140, #bucket#13154, #changed#13169, #delta#13136, #hi#13157, #lo#13156, #start#13137, D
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
    Finch.@finch_kernel function kernel_625ba5bd65484ec28e4fe7a2f367c70b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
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
# arguments: #D_bucket#13138 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13143 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13154 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#13137 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#13136 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#13140 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#13138_prev#13179 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached_heavy#13160 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #remaining#13155 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#13162 :: FiberTensorFType(ElementLevelFType(fv=False)), ##bucket#13154_local#13568 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64), ##start#13137_local#13571 :: LocalScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64), ##delta#13136_local#13574 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##remaining#13155_local#13577 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##D_bucket#13138_prev#13179, #D_bucket#13138, #G_H#13143, #G_L#13140, #bucket#13154, #condition#13162, #delta#13136, #start#13137, D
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
    Finch.@finch_kernel function kernel_905c59a3f93f4f74b0a1730dcc6f9451(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17)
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
# arguments: #start#13137 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#13154 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13136 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#13138_prev#13179 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#13138 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13143 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13140 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#13156 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13157 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #changed#13169 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#13138_prev#13179, #D_bucket#13138, #G_H#13143, #G_L#13140, #bucket#13154, #changed#13169, #delta#13136, #hi#13157, #lo#13156, #start#13137, D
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
    Finch.@finch_kernel function kernel_646dc1ddfec441af8610782dbceb3e4c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v8[] := (v0[] + (v1[] * v2[]))
        v9[] := (v0[] + ((v1[] + 1) * v2[]))
        v10[] := true
        return v3,v4,v5,v6,v1,v10,v2,v9,v8,v0,v7
    end
end)

# block kernel 14
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#13156 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13157 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#13140 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#13138_prev#13179 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13143 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#13154 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13136 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13137 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_prev#13170 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#13138 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13138_prev#13177 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13158 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #changed#13169 :: FiberTensorFType(ElementLevelFType(fv=False)), ##lo#13156_local#13709 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#13157_local#13712 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##changed#13169_local#13715 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##D_bucket#13138_prev#13177, ##D_bucket#13138_prev#13179, #D_bucket#13138, #G_H#13143, #G_L#13140, #bucket#13154, #changed#13169, #delta#13136, #hi#13157, #lo#13156, #start#13137, D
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
    Finch.@finch_kernel function kernel_01d03619582841f5822c64d126e18086(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#13156 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13157 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#13138_prev#13177 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#13140 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#13138_prev#13179 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13143 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#13154 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13136 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13137 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_prev#13170 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#13138 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13178 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_reached#13158 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #changed#13169 :: FiberTensorFType(ElementLevelFType(fv=False)), ##lo#13156_local#13818 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#13157_local#13821 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##changed#13169_local#13824 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##D_bucket#13138_prev#13177, ##D_bucket#13138_prev#13179, #D_bucket#13138, #G_H#13143, #G_L#13140, #bucket#13154, #changed#13169, #delta#13136, #hi#13157, #lo#13156, #start#13137, D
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
    Finch.@finch_kernel function kernel_aa9e19e4c0ce48718743571d225d583b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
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
# arguments: ##D_bucket#13138_prev#13179 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#13138 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13143 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13154 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#13137 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#13136 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#13140 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13180 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_reached_heavy#13160 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #remaining#13155 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#13162 :: FiberTensorFType(ElementLevelFType(fv=False)), ##bucket#13154_local#13757 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64), ##start#13137_local#13760 :: LocalScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64), ##delta#13136_local#13763 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##remaining#13155_local#13766 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##D_bucket#13138_prev#13179, #D_bucket#13138, #G_H#13143, #G_L#13140, #bucket#13154, #condition#13162, #delta#13136, #start#13137, D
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
    Finch.@finch_kernel function kernel_167c6717278447e2aa0a7f74cf971369(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v19)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#13172 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #changed#13172, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_0f5cb431097e462496cb92d3d5a223dc(v0,v1,v2)
        v2[] := true
        return v2,v0,v1
    end
end)

# block kernel 18
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#13181 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #changed#13172 :: FiberTensorFType(ElementLevelFType(fv=False)), ##changed#13172_local#13847 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: #D_prev#13181, #changed#13172, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = 1
    Finch.@finch_kernel function kernel_c596226940a649ca9deb5c54ae3deaa3(v0,v1,v2,v3,v4,v5,v6)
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
# arguments: D_new :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#13181 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13182 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #changed#13172 :: FiberTensorFType(ElementLevelFType(fv=False)), ##changed#13172_local#13874 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: #D_prev#13181, #changed#13172, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = 1
    Finch.@finch_kernel function kernel_284b2829fe6d402fbdd90bfdc37f6e11(v0,v1,v2,v3,v4,v5,v6,v7)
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
    local nG0, D, _ok_13164, _condition_13165, __ok_13164_local_13208, _delta_13136, _start_13137, __start_13137_local_13223, _init_arg_13139, _D_bucket_13138, _ok_13146, _condition_13163, __delta_13136_local_13255, __ok_13146_local_13258, _bucket_13147, _remaining_13148, _condition_13153, _lo_13149, _hi_13150, _changed_13166, _D_prev_13167, _D_reached_13151, __lo_13149_local_13366, __hi_13150_local_13369, __changed_13166_local_13372, __D_bucket_13138_prev_13175, _active_13176, __lo_13149_local_13447, __hi_13150_local_13450, __changed_13166_local_13453, __bucket_13147_local_13393, __start_13137_local_13396, __delta_13136_local_13399, __remaining_13148_local_13402, _G_L_13140, _G_H_13143, _bucket_13154, _remaining_13155, _condition_13162, __delta_13136_local_13310, _lo_13156, _hi_13157, _changed_13169, _D_prev_13170, __D_bucket_13138_prev_13177, _D_reached_13158, __lo_13156_local_13524, __hi_13157_local_13527, __changed_13169_local_13530, _active_13178, __lo_13156_local_13626, __hi_13157_local_13629, __changed_13169_local_13632, __D_bucket_13138_prev_13179, _D_reached_heavy_13160, __bucket_13154_local_13568, __start_13137_local_13571, __delta_13136_local_13574, __remaining_13155_local_13577, __lo_13156_local_13709, __hi_13157_local_13712, __changed_13169_local_13715, __lo_13156_local_13818, __hi_13157_local_13821, __changed_13169_local_13824, _active_13180, __bucket_13154_local_13757, __start_13137_local_13760, __delta_13136_local_13763, __remaining_13155_local_13766, _changed_13172, _D_prev_13181, D_new, __changed_13172_local_13847, _active_13182, __changed_13172_local_13874
    glam_args = (G, source, )
    nG0 = glam_size(G, 0)
    D = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(nG0[]))), Int(nG0[])))
    nG0 = glam_release!(nG0, glam_args)
    _ok_13164 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _condition_13165 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    __ok_13164_local_13208 = Finch.Scalar{true, Bool}(true)
    (_condition_13165, D, G, ) = kernel_c36cbbee01ef4e2dacb960a83ac66c4d(D, source, G, _ok_13164, _condition_13165, __ok_13164_local_13208, finch_size(G, 0), finch_size(G, 1))
    __ok_13164_local_13208 = glam_release!(__ok_13164_local_13208, glam_args)
    _ok_13164 = glam_release!(_ok_13164, glam_args)
    if _condition_13165[]
        _condition_13165 = glam_release!(_condition_13165, glam_args)
        _delta_13136 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        _start_13137 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        __start_13137_local_13223 = Finch.Scalar{Inf, Float64}(Inf)
        (_delta_13136, _start_13137, D, G, ) = kernel_063a5c4ac03142719814d208738aca93(D, G, _delta_13136, _start_13137, __start_13137_local_13223, finch_size(D, 0))
        __start_13137_local_13223 = glam_release!(__start_13137_local_13223, glam_args)
        _init_arg_13139 = glam_size(D, 0)
        _D_bucket_13138 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_13139[]))), Int(_init_arg_13139[])))
        _init_arg_13139 = glam_release!(_init_arg_13139, glam_args)
        _ok_13146 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        _condition_13163 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        __delta_13136_local_13255 = Finch.Scalar{0.0, Float64}(0.0)
        __ok_13146_local_13258 = Finch.Scalar{true, Bool}(true)
        (_D_bucket_13138, _condition_13163, _delta_13136, _start_13137, D, G, ) = kernel_099662bd29db4b229d8d94eed26d263c(G, _delta_13136, _D_bucket_13138, _start_13137, D, _ok_13146, _condition_13163, __delta_13136_local_13255, __ok_13146_local_13258, finch_size(G, 0), finch_size(G, 1))
        __delta_13136_local_13255 = glam_release!(__delta_13136_local_13255, glam_args)
        __ok_13146_local_13258 = glam_release!(__ok_13146_local_13258, glam_args)
        _ok_13146 = glam_release!(_ok_13146, glam_args)
        if _condition_13163[]
            _condition_13163 = glam_release!(_condition_13163, glam_args)
            _bucket_13147 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _remaining_13148 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _condition_13153 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (_bucket_13147, _condition_13153, _delta_13136, _start_13137, D, G, ) = kernel_050f77d8fc0641c3b3999b4e6a6237a2(_delta_13136, _start_13137, D, G, _bucket_13147, _remaining_13148, _condition_13153)
            _D_bucket_13138 = glam_release!(_D_bucket_13138, glam_args)
            _remaining_13148 = glam_release!(_remaining_13148, glam_args)
            while _condition_13153[]
                _condition_13153 = glam_release!(_condition_13153, glam_args)
                _lo_13149 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _hi_13150 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _changed_13166 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (_bucket_13147, _changed_13166, _delta_13136, _hi_13150, _lo_13149, _start_13137, D, G, ) = kernel_6adf33d59b204293ba87c861cf47e5be(_start_13137, _bucket_13147, _delta_13136, D, G, _lo_13149, _hi_13150, _changed_13166)
                while _changed_13166[]
                    _changed_13166 = glam_release!(_changed_13166, glam_args)
                    _D_prev_13167 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                    _D_bucket_13138 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                    _D_reached_13151 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), ))
                    _changed_13166 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __lo_13149_local_13366 = Finch.Scalar{0.0, Float64}(0.0)
                    __hi_13150_local_13369 = Finch.Scalar{0.0, Float64}(0.0)
                    __changed_13166_local_13372 = Finch.Scalar{false, Bool}(false)
                    (__D_bucket_13138_prev_13175, _bucket_13147, _changed_13166, _delta_13136, _hi_13150, _lo_13149, _start_13137, D, G, ) = kernel_77742b4d638f4bd18d7b9fe170c1d089(D, _lo_13149, _hi_13150, G, _bucket_13147, _delta_13136, _start_13137, _D_prev_13167, _D_bucket_13138, _D_reached_13151, _changed_13166, __lo_13149_local_13366, __hi_13150_local_13369, __changed_13166_local_13372, finch_size(D, 0))
                    __changed_13166_local_13372 = glam_release!(__changed_13166_local_13372, glam_args)
                    __hi_13150_local_13369 = glam_release!(__hi_13150_local_13369, glam_args)
                    __lo_13149_local_13366 = glam_release!(__lo_13149_local_13366, glam_args)
                    _D_prev_13167 = glam_release!(_D_prev_13167, glam_args)
                    _D_reached_13151 = glam_release!(_D_reached_13151, glam_args)
                    while _changed_13166[]
                        _changed_13166 = glam_release!(_changed_13166, glam_args)
                        _D_prev_13167 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                        _D_bucket_13138 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                        _active_13176 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(D, 0), ))
                        _D_reached_13151 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), ))
                        _changed_13166 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __lo_13149_local_13447 = Finch.Scalar{0.0, Float64}(0.0)
                        __hi_13150_local_13450 = Finch.Scalar{0.0, Float64}(0.0)
                        __changed_13166_local_13453 = Finch.Scalar{false, Bool}(false)
                        (__D_bucket_13138_prev_13175, _bucket_13147, _changed_13166, _delta_13136, _hi_13150, _lo_13149, _start_13137, D, G, ) = kernel_d10e3f2999634a6b8805fe8c8c4d9fac(D, _lo_13149, _hi_13150, __D_bucket_13138_prev_13175, G, _bucket_13147, _delta_13136, _start_13137, _D_prev_13167, _D_bucket_13138, _active_13176, _D_reached_13151, _changed_13166, __lo_13149_local_13447, __hi_13150_local_13450, __changed_13166_local_13453, finch_size(D, 0))
                        __changed_13166_local_13453 = glam_release!(__changed_13166_local_13453, glam_args)
                        __hi_13150_local_13450 = glam_release!(__hi_13150_local_13450, glam_args)
                        __lo_13149_local_13447 = glam_release!(__lo_13149_local_13447, glam_args)
                        _D_bucket_13138 = glam_release!(_D_bucket_13138, glam_args)
                        _D_prev_13167 = glam_release!(_D_prev_13167, glam_args)
                        _D_reached_13151 = glam_release!(_D_reached_13151, glam_args)
                        _active_13176 = glam_release!(_active_13176, glam_args)
                    end
                    _changed_13166 = glam_release!(_changed_13166, glam_args)
                    break
                end
                _changed_13166 = glam_release!(_changed_13166, glam_args)
                _remaining_13148 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                _condition_13153 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                __bucket_13147_local_13393 = Finch.Scalar{0, Int64}(0)
                __start_13137_local_13396 = Finch.Scalar{Inf, Float64}(Inf)
                __delta_13136_local_13399 = Finch.Scalar{0.0, Float64}(0.0)
                __remaining_13148_local_13402 = Finch.Scalar{0, Int64}(0)
                (_bucket_13147, _condition_13153, _delta_13136, _start_13137, D, G, ) = kernel_a5e774aaf4644ba3aa0cb9f88a05bc7e(_bucket_13147, D, _start_13137, _delta_13136, G, _remaining_13148, _condition_13153, __bucket_13147_local_13393, __start_13137_local_13396, __delta_13136_local_13399, __remaining_13148_local_13402, finch_size(D, 0))
                __bucket_13147_local_13393 = glam_release!(__bucket_13147_local_13393, glam_args)
                __delta_13136_local_13399 = glam_release!(__delta_13136_local_13399, glam_args)
                __remaining_13148_local_13402 = glam_release!(__remaining_13148_local_13402, glam_args)
                __start_13137_local_13396 = glam_release!(__start_13137_local_13396, glam_args)
                _hi_13150 = glam_release!(_hi_13150, glam_args)
                _lo_13149 = glam_release!(_lo_13149, glam_args)
                _remaining_13148 = glam_release!(_remaining_13148, glam_args)
            end
            _condition_13153 = glam_release!(_condition_13153, glam_args)
            _bucket_13147 = glam_release!(_bucket_13147, glam_args)
            _delta_13136 = glam_release!(_delta_13136, glam_args)
            _start_13137 = glam_release!(_start_13137, glam_args)
        else
            _condition_13163 = glam_release!(_condition_13163, glam_args)
            _G_L_13140 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(G, 0), finch_size(G, 1), ))
            _G_H_13143 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(G, 0), finch_size(G, 1), ))
            _bucket_13154 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _remaining_13155 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _condition_13162 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            __delta_13136_local_13310 = Finch.Scalar{0.0, Float64}(0.0)
            (_D_bucket_13138, _G_H_13143, _G_L_13140, _bucket_13154, _condition_13162, _delta_13136, _start_13137, D, ) = kernel_2b2147ceef0045b6b42c16168003e2c9(_delta_13136, G, _D_bucket_13138, _start_13137, D, _G_L_13140, _G_H_13143, _bucket_13154, _remaining_13155, _condition_13162, __delta_13136_local_13310, finch_size(G, 0), finch_size(G, 1))
            __delta_13136_local_13310 = glam_release!(__delta_13136_local_13310, glam_args)
            _remaining_13155 = glam_release!(_remaining_13155, glam_args)
            while _condition_13162[]
                _condition_13162 = glam_release!(_condition_13162, glam_args)
                _lo_13156 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _hi_13157 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _changed_13169 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (_D_bucket_13138, _G_H_13143, _G_L_13140, _bucket_13154, _changed_13169, _delta_13136, _hi_13157, _lo_13156, _start_13137, D, ) = kernel_142a60f79cdb462b8dfc71ea91a34d18(_start_13137, _bucket_13154, _delta_13136, _D_bucket_13138, _G_H_13143, _G_L_13140, D, _lo_13156, _hi_13157, _changed_13169)
                while _changed_13169[]
                    _changed_13169 = glam_release!(_changed_13169, glam_args)
                    _D_bucket_13138 = glam_release!(_D_bucket_13138, glam_args)
                    _D_prev_13170 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                    _D_bucket_13138 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                    __D_bucket_13138_prev_13177 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                    _D_reached_13158 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), ))
                    _changed_13169 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __lo_13156_local_13524 = Finch.Scalar{0.0, Float64}(0.0)
                    __hi_13157_local_13527 = Finch.Scalar{0.0, Float64}(0.0)
                    __changed_13169_local_13530 = Finch.Scalar{false, Bool}(false)
                    (__D_bucket_13138_prev_13177, _D_bucket_13138, _G_H_13143, _G_L_13140, _bucket_13154, _changed_13169, _delta_13136, _hi_13157, _lo_13156, _start_13137, D, ) = kernel_3e70d3950991486f879de8539f90d45e(D, _lo_13156, _hi_13157, _G_L_13140, _G_H_13143, _bucket_13154, _delta_13136, _start_13137, _D_prev_13170, _D_bucket_13138, __D_bucket_13138_prev_13177, _D_reached_13158, _changed_13169, __lo_13156_local_13524, __hi_13157_local_13527, __changed_13169_local_13530, finch_size(D, 0))
                    __changed_13169_local_13530 = glam_release!(__changed_13169_local_13530, glam_args)
                    __hi_13157_local_13527 = glam_release!(__hi_13157_local_13527, glam_args)
                    __lo_13156_local_13524 = glam_release!(__lo_13156_local_13524, glam_args)
                    _D_prev_13170 = glam_release!(_D_prev_13170, glam_args)
                    _D_reached_13158 = glam_release!(_D_reached_13158, glam_args)
                    while _changed_13169[]
                        _changed_13169 = glam_release!(_changed_13169, glam_args)
                        _D_bucket_13138 = glam_release!(_D_bucket_13138, glam_args)
                        _D_prev_13170 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                        _D_bucket_13138 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                        _active_13178 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(D, 0), ))
                        _D_reached_13158 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), ))
                        _changed_13169 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __lo_13156_local_13626 = Finch.Scalar{0.0, Float64}(0.0)
                        __hi_13157_local_13629 = Finch.Scalar{0.0, Float64}(0.0)
                        __changed_13169_local_13632 = Finch.Scalar{false, Bool}(false)
                        (__D_bucket_13138_prev_13177, _D_bucket_13138, _G_H_13143, _G_L_13140, _bucket_13154, _changed_13169, _delta_13136, _hi_13157, _lo_13156, _start_13137, D, ) = kernel_625ba5bd65484ec28e4fe7a2f367c70b(D, _lo_13156, _hi_13157, __D_bucket_13138_prev_13177, _G_L_13140, _G_H_13143, _bucket_13154, _delta_13136, _start_13137, _D_prev_13170, _D_bucket_13138, _active_13178, _D_reached_13158, _changed_13169, __lo_13156_local_13626, __hi_13157_local_13629, __changed_13169_local_13632, finch_size(D, 0))
                        __changed_13169_local_13632 = glam_release!(__changed_13169_local_13632, glam_args)
                        __hi_13157_local_13629 = glam_release!(__hi_13157_local_13629, glam_args)
                        __lo_13156_local_13626 = glam_release!(__lo_13156_local_13626, glam_args)
                        _D_prev_13170 = glam_release!(_D_prev_13170, glam_args)
                        _D_reached_13158 = glam_release!(_D_reached_13158, glam_args)
                        _active_13178 = glam_release!(_active_13178, glam_args)
                    end
                    _changed_13169 = glam_release!(_changed_13169, glam_args)
                    break
                end
                _changed_13169 = glam_release!(_changed_13169, glam_args)
                __D_bucket_13138_prev_13179 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_13138, 0), ))
                _D_reached_heavy_13160 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_H_13143, 1), ))
                _remaining_13155 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                _condition_13162 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                __bucket_13154_local_13568 = Finch.Scalar{0, Int64}(0)
                __start_13137_local_13571 = Finch.Scalar{Inf, Float64}(Inf)
                __delta_13136_local_13574 = Finch.Scalar{0.0, Float64}(0.0)
                __remaining_13155_local_13577 = Finch.Scalar{0, Int64}(0)
                (__D_bucket_13138_prev_13179, _D_bucket_13138, _G_H_13143, _G_L_13140, _bucket_13154, _condition_13162, _delta_13136, _start_13137, D, ) = kernel_905c59a3f93f4f74b0a1730dcc6f9451(_D_bucket_13138, _G_H_13143, D, _bucket_13154, _start_13137, _delta_13136, _G_L_13140, __D_bucket_13138_prev_13179, _D_reached_heavy_13160, _remaining_13155, _condition_13162, __bucket_13154_local_13568, __start_13137_local_13571, __delta_13136_local_13574, __remaining_13155_local_13577, finch_size(_D_bucket_13138, 0), finch_size(_G_H_13143, 1))
                __bucket_13154_local_13568 = glam_release!(__bucket_13154_local_13568, glam_args)
                __delta_13136_local_13574 = glam_release!(__delta_13136_local_13574, glam_args)
                __remaining_13155_local_13577 = glam_release!(__remaining_13155_local_13577, glam_args)
                __start_13137_local_13571 = glam_release!(__start_13137_local_13571, glam_args)
                _D_reached_heavy_13160 = glam_release!(_D_reached_heavy_13160, glam_args)
                _hi_13157 = glam_release!(_hi_13157, glam_args)
                _lo_13156 = glam_release!(_lo_13156, glam_args)
                _remaining_13155 = glam_release!(_remaining_13155, glam_args)
                while _condition_13162[]
                    _condition_13162 = glam_release!(_condition_13162, glam_args)
                    _lo_13156 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _hi_13157 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _changed_13169 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__D_bucket_13138_prev_13179, _D_bucket_13138, _G_H_13143, _G_L_13140, _bucket_13154, _changed_13169, _delta_13136, _hi_13157, _lo_13156, _start_13137, D, ) = kernel_646dc1ddfec441af8610782dbceb3e4c(_start_13137, _bucket_13154, _delta_13136, __D_bucket_13138_prev_13179, _D_bucket_13138, _G_H_13143, _G_L_13140, D, _lo_13156, _hi_13157, _changed_13169)
                    while _changed_13169[]
                        _changed_13169 = glam_release!(_changed_13169, glam_args)
                        _D_bucket_13138 = glam_release!(_D_bucket_13138, glam_args)
                        _D_prev_13170 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                        _D_bucket_13138 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                        __D_bucket_13138_prev_13177 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                        _D_reached_13158 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), ))
                        _changed_13169 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __lo_13156_local_13709 = Finch.Scalar{0.0, Float64}(0.0)
                        __hi_13157_local_13712 = Finch.Scalar{0.0, Float64}(0.0)
                        __changed_13169_local_13715 = Finch.Scalar{false, Bool}(false)
                        (__D_bucket_13138_prev_13177, __D_bucket_13138_prev_13179, _D_bucket_13138, _G_H_13143, _G_L_13140, _bucket_13154, _changed_13169, _delta_13136, _hi_13157, _lo_13156, _start_13137, D, ) = kernel_01d03619582841f5822c64d126e18086(D, _lo_13156, _hi_13157, _G_L_13140, __D_bucket_13138_prev_13179, _G_H_13143, _bucket_13154, _delta_13136, _start_13137, _D_prev_13170, _D_bucket_13138, __D_bucket_13138_prev_13177, _D_reached_13158, _changed_13169, __lo_13156_local_13709, __hi_13157_local_13712, __changed_13169_local_13715, finch_size(D, 0))
                        __changed_13169_local_13715 = glam_release!(__changed_13169_local_13715, glam_args)
                        __hi_13157_local_13712 = glam_release!(__hi_13157_local_13712, glam_args)
                        __lo_13156_local_13709 = glam_release!(__lo_13156_local_13709, glam_args)
                        _D_prev_13170 = glam_release!(_D_prev_13170, glam_args)
                        _D_reached_13158 = glam_release!(_D_reached_13158, glam_args)
                        while _changed_13169[]
                            _changed_13169 = glam_release!(_changed_13169, glam_args)
                            _D_bucket_13138 = glam_release!(_D_bucket_13138, glam_args)
                            _D_prev_13170 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                            _D_bucket_13138 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                            _active_13178 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(D, 0), ))
                            _D_reached_13158 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), ))
                            _changed_13169 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            __lo_13156_local_13818 = Finch.Scalar{0.0, Float64}(0.0)
                            __hi_13157_local_13821 = Finch.Scalar{0.0, Float64}(0.0)
                            __changed_13169_local_13824 = Finch.Scalar{false, Bool}(false)
                            (__D_bucket_13138_prev_13177, __D_bucket_13138_prev_13179, _D_bucket_13138, _G_H_13143, _G_L_13140, _bucket_13154, _changed_13169, _delta_13136, _hi_13157, _lo_13156, _start_13137, D, ) = kernel_aa9e19e4c0ce48718743571d225d583b(D, _lo_13156, _hi_13157, __D_bucket_13138_prev_13177, _G_L_13140, __D_bucket_13138_prev_13179, _G_H_13143, _bucket_13154, _delta_13136, _start_13137, _D_prev_13170, _D_bucket_13138, _active_13178, _D_reached_13158, _changed_13169, __lo_13156_local_13818, __hi_13157_local_13821, __changed_13169_local_13824, finch_size(D, 0))
                            __changed_13169_local_13824 = glam_release!(__changed_13169_local_13824, glam_args)
                            __hi_13157_local_13821 = glam_release!(__hi_13157_local_13821, glam_args)
                            __lo_13156_local_13818 = glam_release!(__lo_13156_local_13818, glam_args)
                            _D_prev_13170 = glam_release!(_D_prev_13170, glam_args)
                            _D_reached_13158 = glam_release!(_D_reached_13158, glam_args)
                            _active_13178 = glam_release!(_active_13178, glam_args)
                        end
                        _changed_13169 = glam_release!(_changed_13169, glam_args)
                        break
                    end
                    _changed_13169 = glam_release!(_changed_13169, glam_args)
                    _active_13180 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(__D_bucket_13138_prev_13179, 0), ))
                    _D_reached_heavy_13160 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_H_13143, 1), ))
                    _remaining_13155 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    _condition_13162 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __bucket_13154_local_13757 = Finch.Scalar{0, Int64}(0)
                    __start_13137_local_13760 = Finch.Scalar{Inf, Float64}(Inf)
                    __delta_13136_local_13763 = Finch.Scalar{0.0, Float64}(0.0)
                    __remaining_13155_local_13766 = Finch.Scalar{0, Int64}(0)
                    (__D_bucket_13138_prev_13179, _D_bucket_13138, _G_H_13143, _G_L_13140, _bucket_13154, _condition_13162, _delta_13136, _start_13137, D, ) = kernel_167c6717278447e2aa0a7f74cf971369(__D_bucket_13138_prev_13179, _D_bucket_13138, _G_H_13143, D, _bucket_13154, _start_13137, _delta_13136, _G_L_13140, _active_13180, _D_reached_heavy_13160, _remaining_13155, _condition_13162, __bucket_13154_local_13757, __start_13137_local_13760, __delta_13136_local_13763, __remaining_13155_local_13766, finch_size(__D_bucket_13138_prev_13179, 0), finch_size(_G_H_13143, 1))
                    __bucket_13154_local_13757 = glam_release!(__bucket_13154_local_13757, glam_args)
                    __delta_13136_local_13763 = glam_release!(__delta_13136_local_13763, glam_args)
                    __remaining_13155_local_13766 = glam_release!(__remaining_13155_local_13766, glam_args)
                    __start_13137_local_13760 = glam_release!(__start_13137_local_13760, glam_args)
                    _D_reached_heavy_13160 = glam_release!(_D_reached_heavy_13160, glam_args)
                    _active_13180 = glam_release!(_active_13180, glam_args)
                    _hi_13157 = glam_release!(_hi_13157, glam_args)
                    _lo_13156 = glam_release!(_lo_13156, glam_args)
                    _remaining_13155 = glam_release!(_remaining_13155, glam_args)
                end
                _condition_13162 = glam_release!(_condition_13162, glam_args)
                break
            end
            _condition_13162 = glam_release!(_condition_13162, glam_args)
            _D_bucket_13138 = glam_release!(_D_bucket_13138, glam_args)
            _G_H_13143 = glam_release!(_G_H_13143, glam_args)
            _G_L_13140 = glam_release!(_G_L_13140, glam_args)
            _bucket_13154 = glam_release!(_bucket_13154, glam_args)
            _delta_13136 = glam_release!(_delta_13136, glam_args)
            _start_13137 = glam_release!(_start_13137, glam_args)
        end
    else
        _condition_13165 = glam_release!(_condition_13165, glam_args)
        _changed_13172 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (_changed_13172, D, G, ) = kernel_0f5cb431097e462496cb92d3d5a223dc(D, G, _changed_13172)
        while _changed_13172[]
            _changed_13172 = glam_release!(_changed_13172, glam_args)
            _D_prev_13181 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
            D_new = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), ))
            _changed_13172 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            __changed_13172_local_13847 = Finch.Scalar{false, Bool}(false)
            (_D_prev_13181, _changed_13172, D, D_new, G, ) = kernel_c596226940a649ca9deb5c54ae3deaa3(D, G, _D_prev_13181, D_new, _changed_13172, __changed_13172_local_13847, finch_size(D, 0))
            __changed_13172_local_13847 = glam_release!(__changed_13172_local_13847, glam_args)
            while _changed_13172[]
                _changed_13172 = glam_release!(_changed_13172, glam_args)
                _active_13182 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(D_new, 0), ))
                _changed_13172 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                __changed_13172_local_13874 = Finch.Scalar{false, Bool}(false)
                (_D_prev_13181, _changed_13172, D, D_new, G, ) = kernel_284b2829fe6d402fbdd90bfdc37f6e11(D_new, _D_prev_13181, D, G, _active_13182, _changed_13172, __changed_13172_local_13874, finch_size(D_new, 0))
                __changed_13172_local_13874 = glam_release!(__changed_13172_local_13874, glam_args)
                _active_13182 = glam_release!(_active_13182, glam_args)
            end
            _changed_13172 = glam_release!(_changed_13172, glam_args)
            break
        end
        _changed_13172 = glam_release!(_changed_13172, glam_args)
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
