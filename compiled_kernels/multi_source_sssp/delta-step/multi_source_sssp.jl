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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #ok#21890 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#21891 :: FiberTensorFType(ElementLevelFType(fv=False)), ##ok#21890_local#21924 :: LocalScalarFType(_fill_value=StaticFill(np.True_), _element_type=finch.bool)
# produces: #condition#21891, D, G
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
    Finch.@finch_kernel function kernel_c531b8d993ae4fd9a1845839a11c3cd7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#21858 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#21859 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##start#21859_local#21941 :: LocalScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: #delta#21858, #start#21859, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v4 = Finch.Scalar{Inf, Float64}(Inf)
        v5 = 1
        v6 = 1
    Finch.@finch_kernel function kernel_73592586c6b94fbfb689a719bc0175f6(v0,v1,v2,v3,v4,v5,v6)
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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#21858 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#21860 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #start#21859 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #ok#21869 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#21889 :: FiberTensorFType(ElementLevelFType(fv=False)), ##delta#21858_local#21976 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##ok#21869_local#21979 :: LocalScalarFType(_fill_value=StaticFill(np.True_), _element_type=finch.bool)
# produces: #D_bucket#21860, #condition#21889, #delta#21858, #start#21859, D, G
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
    Finch.@finch_kernel function kernel_663665b73cf54dba82ef855c680a6115(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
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
# arguments: #delta#21858 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#21859 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#21870 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#21871 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#21877 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #bucket#21870, #condition#21877, #delta#21858, #start#21859, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_0cb3e92c41d8405ea10430a3da61bc39(v0,v1,v2,v3,v4,v5,v6)
        v4[] := 0
        v5[] := 1
        v6 .= false
        v6[] <<Finch.initwrite(false)>>= (v5[] > 0)
        return v4,v6,v0,v1,v2,v3
    end
end)

# block kernel 4
# arguments: #start#21859 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#21870 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#21858 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#21872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#21873 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #changed#21892 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #bucket#21870, #changed#21892, #delta#21858, #hi#21873, #lo#21872, #start#21859, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_1ca284c55117413fb5a91a76de806193(v0,v1,v2,v3,v4,v5,v6,v7)
        v5[] := (v0[] + (v1[] * v2[]))
        v6[] := (v0[] + ((v1[] + 1) * v2[]))
        v7[] := true
        return v1,v7,v2,v6,v5,v0,v3,v4
    end
end)

# block kernel 5
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#21872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#21873 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#21870 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#21858 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#21859 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_prev#21893 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#21860 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#21874 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #changed#21892 :: FiberTensorFType(ElementLevelFType(fv=False)), ##lo#21872_local#22100 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#21873_local#22103 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##changed#21892_local#22106 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: #bucket#21870, #changed#21892, #delta#21858, #hi#21873, #lo#21872, #start#21859, D, G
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
    Finch.@finch_kernel function kernel_1a57e373dc20440fa703b6f178ba4ab6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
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
# arguments: #bucket#21870 :: FiberTensorFType(ElementLevelFType(fv=0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #start#21859 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#21858 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #remaining#21871 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#21877 :: FiberTensorFType(ElementLevelFType(fv=False)), ##bucket#21870_local#22129 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64), ##start#21859_local#22132 :: LocalScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64), ##delta#21858_local#22135 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##remaining#21871_local#22138 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: #bucket#21870, #condition#21877, #delta#21858, #start#21859, D, G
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
    Finch.@finch_kernel function kernel_d96b9a10fb62414db976de38f4f8d630(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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
# arguments: #delta#21858 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#21860 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #start#21859 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#21863 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#21866 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#21878 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#21879 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#21888 :: FiberTensorFType(ElementLevelFType(fv=False)), ##delta#21858_local#22034 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: #D_bucket#21860, #G_H#21866, #G_L#21863, #bucket#21878, #condition#21888, #delta#21858, #start#21859, D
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
    Finch.@finch_kernel function kernel_144196c69de046c9a0f915cd006d01c6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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
# arguments: #start#21859 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#21878 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#21858 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#21860 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#21866 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#21863 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#21880 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#21881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #changed#21896 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#21860, #G_H#21866, #G_L#21863, #bucket#21878, #changed#21896, #delta#21858, #hi#21881, #lo#21880, #start#21859, D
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
    Finch.@finch_kernel function kernel_fd3b728780554ca387e7f1108302ac40(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v7[] := (v0[] + (v1[] * v2[]))
        v8[] := (v0[] + ((v1[] + 1) * v2[]))
        v9[] := true
        return v3,v4,v5,v1,v9,v2,v8,v7,v0,v6
    end
end)

# block kernel 9
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#21880 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#21881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#21863 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#21866 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#21878 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#21858 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#21859 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_prev#21897 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#21860 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#21882 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #changed#21896 :: FiberTensorFType(ElementLevelFType(fv=False)), ##lo#21880_local#22216 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#21881_local#22219 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##changed#21896_local#22222 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: #D_bucket#21860, #G_H#21866, #G_L#21863, #bucket#21878, #changed#21896, #delta#21858, #hi#21881, #lo#21880, #start#21859, D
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
    Finch.@finch_kernel function kernel_0a21bcfbad3a4ea6be35bed23b133645(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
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
# arguments: #D_bucket#21860 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#21866 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#21878 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#21859 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#21858 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#21863 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#21885 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #remaining#21879 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#21888 :: FiberTensorFType(ElementLevelFType(fv=False)), ##bucket#21878_local#22262 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64), ##start#21859_local#22265 :: LocalScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64), ##delta#21858_local#22268 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##remaining#21879_local#22271 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: #D_bucket#21860, #G_H#21866, #G_L#21863, #bucket#21878, #condition#21888, #delta#21858, #start#21859, D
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
    Finch.@finch_kernel function kernel_a23469e871a84041bab7b2d317197f67(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#21900 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #changed#21900, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_b6951d831d844b3984af193f84327c8f(v0,v1,v2)
        v2[] := true
        return v2,v0,v1
    end
end)

# block kernel 12
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#21901 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #changed#21900 :: FiberTensorFType(ElementLevelFType(fv=False)), ##changed#21900_local#22301 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: #changed#21900, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = 1
        v7 = 1
    Finch.@finch_kernel function kernel_762ba5da84764b669ef30a33d99ca725(v0,v1,v2,v3,v4,v5,v6,v7)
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
    local D, _ok_21890, _condition_21891, __ok_21890_local_21924, _delta_21858, _start_21859, __start_21859_local_21941, _init_arg_21861, _init_arg_21862, _D_bucket_21860, _ok_21869, _condition_21889, __delta_21858_local_21976, __ok_21869_local_21979, _bucket_21870, _remaining_21871, _condition_21877, _lo_21872, _hi_21873, _changed_21892, _D_prev_21893, _D_reached_21874, __lo_21872_local_22100, __hi_21873_local_22103, __changed_21892_local_22106, __bucket_21870_local_22129, __start_21859_local_22132, __delta_21858_local_22135, __remaining_21871_local_22138, _G_L_21863, _G_H_21866, _bucket_21878, _remaining_21879, _condition_21888, __delta_21858_local_22034, _lo_21880, _hi_21881, _changed_21896, _D_prev_21897, _D_reached_21882, __lo_21880_local_22216, __hi_21881_local_22219, __changed_21896_local_22222, _D_reached_heavy_21885, __bucket_21878_local_22262, __start_21859_local_22265, __delta_21858_local_22268, __remaining_21879_local_22271, _changed_21900, _D_prev_21901, D_new, __changed_21900_local_22301
    glam_args = (G, S, )
    D = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(S, 0), finch_size(S, 1), ))
    _ok_21890 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _condition_21891 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    __ok_21890_local_21924 = Finch.Scalar{true, Bool}(true)
    (_condition_21891, D, G, ) = kernel_c531b8d993ae4fd9a1845839a11c3cd7(S, G, D, _ok_21890, _condition_21891, __ok_21890_local_21924, finch_size(S, 0), finch_size(S, 1), finch_size(G, 0), finch_size(G, 1))
    __ok_21890_local_21924 = glam_release!(__ok_21890_local_21924, glam_args)
    _ok_21890 = glam_release!(_ok_21890, glam_args)
    if _condition_21891[]
        _condition_21891 = glam_release!(_condition_21891, glam_args)
        _delta_21858 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _start_21859 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
        __start_21859_local_21941 = Finch.Scalar{Inf, Float64}(Inf)
        (_delta_21858, _start_21859, D, G, ) = kernel_73592586c6b94fbfb689a719bc0175f6(D, G, _delta_21858, _start_21859, __start_21859_local_21941, finch_size(D, 0), finch_size(D, 1))
        __start_21859_local_21941 = glam_release!(__start_21859_local_21941, glam_args)
        _init_arg_21861 = glam_size(D, 0)
        _init_arg_21862 = glam_size(D, 1)
        _D_bucket_21860 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_21861[]) * Int(_init_arg_21862[]))), Int(_init_arg_21862[])), Int(_init_arg_21861[])))
        _init_arg_21861 = glam_release!(_init_arg_21861, glam_args)
        _init_arg_21862 = glam_release!(_init_arg_21862, glam_args)
        _ok_21869 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _condition_21889 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        __delta_21858_local_21976 = Finch.Scalar{0.0, Float64}(0.0)
        __ok_21869_local_21979 = Finch.Scalar{true, Bool}(true)
        (_D_bucket_21860, _condition_21889, _delta_21858, _start_21859, D, G, ) = kernel_663665b73cf54dba82ef855c680a6115(G, _delta_21858, _D_bucket_21860, _start_21859, D, _ok_21869, _condition_21889, __delta_21858_local_21976, __ok_21869_local_21979, finch_size(G, 0), finch_size(G, 1))
        __delta_21858_local_21976 = glam_release!(__delta_21858_local_21976, glam_args)
        __ok_21869_local_21979 = glam_release!(__ok_21869_local_21979, glam_args)
        _ok_21869 = glam_release!(_ok_21869, glam_args)
        if _condition_21889[]
            _condition_21889 = glam_release!(_condition_21889, glam_args)
            _bucket_21870 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _remaining_21871 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _condition_21877 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_bucket_21870, _condition_21877, _delta_21858, _start_21859, D, G, ) = kernel_0cb3e92c41d8405ea10430a3da61bc39(_delta_21858, _start_21859, D, G, _bucket_21870, _remaining_21871, _condition_21877)
            _D_bucket_21860 = glam_release!(_D_bucket_21860, glam_args)
            _remaining_21871 = glam_release!(_remaining_21871, glam_args)
            while _condition_21877[]
                _condition_21877 = glam_release!(_condition_21877, glam_args)
                _lo_21872 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_21873 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _changed_21892 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_bucket_21870, _changed_21892, _delta_21858, _hi_21873, _lo_21872, _start_21859, D, G, ) = kernel_1ca284c55117413fb5a91a76de806193(_start_21859, _bucket_21870, _delta_21858, D, G, _lo_21872, _hi_21873, _changed_21892)
                while _changed_21892[]
                    _changed_21892 = glam_release!(_changed_21892, glam_args)
                    _D_prev_21893 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                    _D_bucket_21860 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                    _D_reached_21874 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), finch_size(D, 1), ))
                    _changed_21892 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __lo_21872_local_22100 = Finch.Scalar{0.0, Float64}(0.0)
                    __hi_21873_local_22103 = Finch.Scalar{0.0, Float64}(0.0)
                    __changed_21892_local_22106 = Finch.Scalar{false, Bool}(false)
                    (_bucket_21870, _changed_21892, _delta_21858, _hi_21873, _lo_21872, _start_21859, D, G, ) = kernel_1a57e373dc20440fa703b6f178ba4ab6(D, _lo_21872, _hi_21873, G, _bucket_21870, _delta_21858, _start_21859, _D_prev_21893, _D_bucket_21860, _D_reached_21874, _changed_21892, __lo_21872_local_22100, __hi_21873_local_22103, __changed_21892_local_22106, finch_size(D, 0), finch_size(D, 1))
                    __changed_21892_local_22106 = glam_release!(__changed_21892_local_22106, glam_args)
                    __hi_21873_local_22103 = glam_release!(__hi_21873_local_22103, glam_args)
                    __lo_21872_local_22100 = glam_release!(__lo_21872_local_22100, glam_args)
                    _D_bucket_21860 = glam_release!(_D_bucket_21860, glam_args)
                    _D_prev_21893 = glam_release!(_D_prev_21893, glam_args)
                    _D_reached_21874 = glam_release!(_D_reached_21874, glam_args)
                end
                _changed_21892 = glam_release!(_changed_21892, glam_args)
                _remaining_21871 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _condition_21877 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __bucket_21870_local_22129 = Finch.Scalar{0, Int64}(0)
                __start_21859_local_22132 = Finch.Scalar{Inf, Float64}(Inf)
                __delta_21858_local_22135 = Finch.Scalar{0.0, Float64}(0.0)
                __remaining_21871_local_22138 = Finch.Scalar{0, Int64}(0)
                (_bucket_21870, _condition_21877, _delta_21858, _start_21859, D, G, ) = kernel_d96b9a10fb62414db976de38f4f8d630(_bucket_21870, D, _start_21859, _delta_21858, G, _remaining_21871, _condition_21877, __bucket_21870_local_22129, __start_21859_local_22132, __delta_21858_local_22135, __remaining_21871_local_22138, finch_size(D, 0), finch_size(D, 1))
                __bucket_21870_local_22129 = glam_release!(__bucket_21870_local_22129, glam_args)
                __delta_21858_local_22135 = glam_release!(__delta_21858_local_22135, glam_args)
                __remaining_21871_local_22138 = glam_release!(__remaining_21871_local_22138, glam_args)
                __start_21859_local_22132 = glam_release!(__start_21859_local_22132, glam_args)
                _hi_21873 = glam_release!(_hi_21873, glam_args)
                _lo_21872 = glam_release!(_lo_21872, glam_args)
                _remaining_21871 = glam_release!(_remaining_21871, glam_args)
            end
            _condition_21877 = glam_release!(_condition_21877, glam_args)
            _bucket_21870 = glam_release!(_bucket_21870, glam_args)
            _delta_21858 = glam_release!(_delta_21858, glam_args)
            _start_21859 = glam_release!(_start_21859, glam_args)
        else
            _condition_21889 = glam_release!(_condition_21889, glam_args)
            _G_L_21863 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            _G_H_21866 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            _bucket_21878 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _remaining_21879 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _condition_21888 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            __delta_21858_local_22034 = Finch.Scalar{0.0, Float64}(0.0)
            (_D_bucket_21860, _G_H_21866, _G_L_21863, _bucket_21878, _condition_21888, _delta_21858, _start_21859, D, ) = kernel_144196c69de046c9a0f915cd006d01c6(_delta_21858, G, _D_bucket_21860, _start_21859, D, _G_L_21863, _G_H_21866, _bucket_21878, _remaining_21879, _condition_21888, __delta_21858_local_22034, finch_size(G, 0), finch_size(G, 1))
            __delta_21858_local_22034 = glam_release!(__delta_21858_local_22034, glam_args)
            _remaining_21879 = glam_release!(_remaining_21879, glam_args)
            while _condition_21888[]
                _condition_21888 = glam_release!(_condition_21888, glam_args)
                _lo_21880 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_21881 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _changed_21896 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_D_bucket_21860, _G_H_21866, _G_L_21863, _bucket_21878, _changed_21896, _delta_21858, _hi_21881, _lo_21880, _start_21859, D, ) = kernel_fd3b728780554ca387e7f1108302ac40(_start_21859, _bucket_21878, _delta_21858, _D_bucket_21860, _G_H_21866, _G_L_21863, D, _lo_21880, _hi_21881, _changed_21896)
                while _changed_21896[]
                    _changed_21896 = glam_release!(_changed_21896, glam_args)
                    _D_bucket_21860 = glam_release!(_D_bucket_21860, glam_args)
                    _D_prev_21897 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                    _D_bucket_21860 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                    _D_reached_21882 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), finch_size(D, 1), ))
                    _changed_21896 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __lo_21880_local_22216 = Finch.Scalar{0.0, Float64}(0.0)
                    __hi_21881_local_22219 = Finch.Scalar{0.0, Float64}(0.0)
                    __changed_21896_local_22222 = Finch.Scalar{false, Bool}(false)
                    (_D_bucket_21860, _G_H_21866, _G_L_21863, _bucket_21878, _changed_21896, _delta_21858, _hi_21881, _lo_21880, _start_21859, D, ) = kernel_0a21bcfbad3a4ea6be35bed23b133645(D, _lo_21880, _hi_21881, _G_L_21863, _G_H_21866, _bucket_21878, _delta_21858, _start_21859, _D_prev_21897, _D_bucket_21860, _D_reached_21882, _changed_21896, __lo_21880_local_22216, __hi_21881_local_22219, __changed_21896_local_22222, finch_size(D, 0), finch_size(D, 1))
                    __changed_21896_local_22222 = glam_release!(__changed_21896_local_22222, glam_args)
                    __hi_21881_local_22219 = glam_release!(__hi_21881_local_22219, glam_args)
                    __lo_21880_local_22216 = glam_release!(__lo_21880_local_22216, glam_args)
                    _D_prev_21897 = glam_release!(_D_prev_21897, glam_args)
                    _D_reached_21882 = glam_release!(_D_reached_21882, glam_args)
                end
                _changed_21896 = glam_release!(_changed_21896, glam_args)
                _D_reached_heavy_21885 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_21860, 0), finch_size(_G_H_21866, 1), ))
                _remaining_21879 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _condition_21888 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __bucket_21878_local_22262 = Finch.Scalar{0, Int64}(0)
                __start_21859_local_22265 = Finch.Scalar{Inf, Float64}(Inf)
                __delta_21858_local_22268 = Finch.Scalar{0.0, Float64}(0.0)
                __remaining_21879_local_22271 = Finch.Scalar{0, Int64}(0)
                (_D_bucket_21860, _G_H_21866, _G_L_21863, _bucket_21878, _condition_21888, _delta_21858, _start_21859, D, ) = kernel_a23469e871a84041bab7b2d317197f67(_D_bucket_21860, _G_H_21866, D, _bucket_21878, _start_21859, _delta_21858, _G_L_21863, _D_reached_heavy_21885, _remaining_21879, _condition_21888, __bucket_21878_local_22262, __start_21859_local_22265, __delta_21858_local_22268, __remaining_21879_local_22271, finch_size(_D_bucket_21860, 0), finch_size(_D_bucket_21860, 1), finch_size(_G_H_21866, 1))
                __bucket_21878_local_22262 = glam_release!(__bucket_21878_local_22262, glam_args)
                __delta_21858_local_22268 = glam_release!(__delta_21858_local_22268, glam_args)
                __remaining_21879_local_22271 = glam_release!(__remaining_21879_local_22271, glam_args)
                __start_21859_local_22265 = glam_release!(__start_21859_local_22265, glam_args)
                _D_reached_heavy_21885 = glam_release!(_D_reached_heavy_21885, glam_args)
                _hi_21881 = glam_release!(_hi_21881, glam_args)
                _lo_21880 = glam_release!(_lo_21880, glam_args)
                _remaining_21879 = glam_release!(_remaining_21879, glam_args)
            end
            _condition_21888 = glam_release!(_condition_21888, glam_args)
            _D_bucket_21860 = glam_release!(_D_bucket_21860, glam_args)
            _G_H_21866 = glam_release!(_G_H_21866, glam_args)
            _G_L_21863 = glam_release!(_G_L_21863, glam_args)
            _bucket_21878 = glam_release!(_bucket_21878, glam_args)
            _delta_21858 = glam_release!(_delta_21858, glam_args)
            _start_21859 = glam_release!(_start_21859, glam_args)
        end
    else
        _condition_21891 = glam_release!(_condition_21891, glam_args)
        _changed_21900 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_changed_21900, D, G, ) = kernel_b6951d831d844b3984af193f84327c8f(D, G, _changed_21900)
        while _changed_21900[]
            _changed_21900 = glam_release!(_changed_21900, glam_args)
            _D_prev_21901 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
            D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
            _changed_21900 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            __changed_21900_local_22301 = Finch.Scalar{false, Bool}(false)
            (_changed_21900, D, G, ) = kernel_762ba5da84764b669ef30a33d99ca725(D, G, _D_prev_21901, D_new, _changed_21900, __changed_21900_local_22301, finch_size(D, 0), finch_size(D, 1))
            __changed_21900_local_22301 = glam_release!(__changed_21900_local_22301, glam_args)
            _D_prev_21901 = glam_release!(_D_prev_21901, glam_args)
            D_new = glam_release!(D_new, glam_args)
        end
        _changed_21900 = glam_release!(_changed_21900, glam_args)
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
