module Glam_sssp

using Finch
import ..FinchInterop

const GLAM_ARG_NAMES = ("G", "source", )

first_arg(x, y...) = x
# Python modes count from the last Julia axis, starting at 0.
finch_size(t, mode) = size(t)[length(size(t)) - mode]

# finch-tensor passes tensors to kernels with their storage in
# FinchInterop.Buffers, and their index storage 0-based in a PlusOneVector
# around one, so the tensors built in Julia keep their storage in the same.
glam_buffer(data::Vector) = FinchInterop.Buffer(data)
glam_index_buffer(data::Vector) = Finch.PlusOneVector(FinchInterop.Buffer(data))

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
    return Finch.Tensor(Finch.ElementLevel(false, glam_buffer(Bool[found])))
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
    return Finch.Tensor(Finch.ElementLevel(0.0, glam_buffer(Float64[glam_child_positions(lvl)])))
end

# The extent of axis `axis` of A, 0-based, as an Int64 scalar with fill 0.
function glam_size(A, axis)
    return Finch.Tensor(Finch.ElementLevel(0, glam_buffer(Int64[size(A)[ndims(A) - axis]])))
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
# 0-based, as the kernels take them.
function glam_diagonal(n)
    n = Int(n[])
    lvl = Finch.ElementLevel(false, glam_buffer(fill(true, n)))
    lvl = Finch.SparseListLevel(
        lvl, n, glam_index_buffer(collect(0:n)), glam_index_buffer(collect(0:(n - 1)))
    )
    return Finch.Tensor(Finch.DenseLevel(lvl, n))
end

# Ranges the GLAM backend builds outside of Finch kernels.

# The Dense Int64 vector 0, 1, ..., n - 1 with fill 0, where n is a scalar:
# entry i holds its own 0-based index.
function glam_arange(n)
    n = Int(n[])
    return Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, glam_buffer(collect(0:(n - 1)))), n))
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
    return Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, glam_buffer(deg)), n))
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
    return Finch.Tensor(Finch.ElementLevel(0.0, glam_buffer(Float64[count[] / outer])))
end

# The entries of A which are not its fill, as an Int64 scalar with fill 0.
function glam_count_nnz(A)
    fill = Finch.fill_value(A)
    n = count(x -> !isequal(x, fill), A)
    return Finch.Tensor(Finch.ElementLevel(0, glam_buffer(Int64[n])))
end

# block kernel 0
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), source :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #ok#16023 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#16024 :: FiberTensorFType(ElementLevelFType(fv=False)), ##ok#16023_local#16061 :: FiberTensorFType(ElementLevelFType(fv=True))
# produces: #condition#16024, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(true, FinchInterop.Buffer(Bool[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v5 = Finch.Scalar{true, Bool}(true)
        v7 = 1
        v8 = 1
    Finch.@finch_kernel function kernel_1cc15de2d8e94ea98790c292a6adcbb0(v0,v1,v2,v3,v4,v5,v7,v8)
        v0 .= Inf
        v0[identity(v1[] + 1)] <<Finch.initwrite(Inf)>>= 0.0
        v5 .= true
        for v9 = 1:v7
            for v10 = 1:v8
                v5[] <<Finch.logical_and>>= (0 <= v2[v10,v9])
            end
        end
        v4 .= false
        v4[] <<Finch.initwrite(false)>>= v5[]
        return v4,v0,v2
    end
end)

# block kernel 1
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#15995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#15996 :: FiberTensorFType(ElementLevelFType(fv=inf)), #ok#16005 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#16022 :: FiberTensorFType(ElementLevelFType(fv=False)), ##delta#15995_local#16082 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##start#15996_local#16085 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##ok#16005_local#16088 :: FiberTensorFType(ElementLevelFType(fv=True))
# produces: #condition#16022, #delta#15995, #start#15996, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(true, FinchInterop.Buffer(Bool[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{Inf, Float64}(Inf)
        v8 = Finch.Scalar{true, Bool}(true)
        v9 = 1
        v10 = 1
        v11 = 1
    Finch.@finch_kernel function kernel_bb7a03aee1fd410d9ceb50a625999051(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v6 .= 0.0
        v6[] := v2[]
        v6[] := 2.0
        v7 .= Inf
        for v12 = 1:v9
            v7[] <<min>>= v0[v12]
        end
        v8 .= true
        for v13 = 1:v10
            for v14 = 1:v11
                let v15 = v1[v14,v13]
                    v8[] <<Finch.logical_and>>= Finch.logical_or(isequal(v15,Inf),iszero((v6[] <= v15)))
                end
            end
        end
        v5 .= false
        v5[] <<Finch.initwrite(false)>>= v8[]
        v2 .= 0.0
        v2[] := v6[]
        v3 .= Inf
        v3[] := v7[]
        return v5,v2,v3,v0,v1
    end
end)

# block kernel 2
# arguments: #delta#15995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#15996 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16006 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#16007 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16012 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #bucket#16006, #condition#16012, #delta#15995, #start#15996, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
    Finch.@finch_kernel function kernel_36478c8e7b9242fa8a6e45a462e3c0ee(v0,v1,v2,v3,v4,v5,v6)
        v4[] := 0
        v5[] := 1
        v6 .= false
        v6[] <<Finch.initwrite(false)>>= (v5[] > 0)
        return v4,v6,v0,v1,v2,v3
    end
end)

# block kernel 3
# arguments: #start#15996 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#16006 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#15995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#16008 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16009 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#15997 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #changed#16025 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#15997, #bucket#16006, #changed#16025, #delta#15995, #hi#16009, #lo#16008, #start#15996, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v9 = 1
    Finch.@finch_kernel function kernel_ec0f033abcce4347a4882e5ecb9640fd(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v5[] := (v0[] + (v1[] * v2[]))
        v6[] := (v0[] + ((v1[] + 1) * v2[]))
        v7 .= Inf
        for v13 = 1:v9
            v7[v13] <<Finch.initwrite(Inf)>>= v3[v13]
        end
        v8[] := true
        return v7,v1,v8,v2,v6,v5,v0,v3,v4
    end
end)

# block kernel 4
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#16008 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16009 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#15997 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16006 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#15995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#15996 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##D_bucket#15997_prev#16034 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#16010 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #changed#16025 :: FiberTensorFType(ElementLevelFType(fv=False)), ##lo#16008_local#16205 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##hi#16009_local#16208 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##changed#16025_local#16211 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#15997_prev#16034, #D_bucket#15997, #D_reached#16010, #bucket#16006, #changed#16025, #delta#15995, #hi#16009, #lo#16008, #start#15996, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v10 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{false, Bool}(false)
        v14 = 1
    Finch.@finch_kernel function kernel_b3211826d6c843089f907814632bb7f2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v11 .= 0.0
        v11[] := v1[]
        v12 .= 0.0
        v12[] := v2[]
        v8 .= Inf
        v9 .= Inf
        for v20 = 1:v14
            let v21 = v0[v20]
                v8[v20] <<Finch.initwrite(Inf)>>= v21
                if !isequal(v21,Inf)
                    for v22 = 1:v14
                        let v23 = v3[v22,v20]
                            if !isequal((ifelse(Finch.logical_and((v21 >= v11[]),(v21 < v12[])),v21,Inf) + v23),Inf)
                                v9[v22] <<min>>= (ifelse(Finch.logical_and((v21 >= v11[]),(v21 < v12[])),v21,Inf) + v23)
                            end
                        end
                    end
                end
            end
        end
        for v24 = 1:v14
            v4[v24] <<min>>= v9[v24]
        end
        v13 .= false
        for v25 = 1:v14
            v13[] <<Finch.logical_or>>= ifelse(!isequal(v9[v25],Inf),!isequal(v4[v25],v0[v25]),false)
        end
        v10 .= false
        v10[] := v13[]
        return v8,v4,v9,v5,v10,v6,v2,v1,v7,v3
    end
end)

# block kernel 5
# arguments: #D_reached#16010 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#15997_prev#16034 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#15997 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#16008 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16009 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16006 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#15995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#15996 :: FiberTensorFType(ElementLevelFType(fv=inf)), #active#16035 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #changed#16025 :: FiberTensorFType(ElementLevelFType(fv=False)), ##lo#16008_local#16282 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##hi#16009_local#16285 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##changed#16025_local#16288 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#15997_prev#16034, #D_bucket#15997, #D_reached#16010, #bucket#16006, #changed#16025, #delta#15995, #hi#16009, #lo#16008, #start#15996, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v10 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{false, Bool}(false)
        v14 = 1
    Finch.@finch_kernel function kernel_bcdc0242dc474fbaa39e6694d8a7fa49(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v11 .= 0.0
        v11[] := v3[]
        v12 .= 0.0
        v12[] := v4[]
        v9 .= false
        for v20 = 1:v14
            let v21 = v2[v20]
                let v22 = v1[v20]
                    let v23 = v0[v20]
                        if !isequal(ifelse(!isequal(v23,Inf),!isequal(v22,v21),false),false)
                            v9[v20] <<Finch.initwrite(false)>>= ifelse(!isequal(v23,Inf),!isequal(v22,v21),false)
                        end
                    end
                end
            end
        end
        v0 .= Inf
        for v24 = 1:v14
            let v25 = v2[v24]
                let v26 = v9[v24]
                    if v26
                        v1[v24] := v25
                    end
                    if !isequal(v26,false)
                        if !isequal(v25,Inf)
                            for v27 = 1:v14
                                let v28 = v5[v27,v24]
                                    if !isequal((ifelse(v26,0,Inf) + ifelse(Finch.logical_and((v25 >= v11[]),(v25 < v12[])),v25,Inf) + v28),Inf)
                                        v0[v27] <<min>>= (ifelse(v26,0,Inf) + ifelse(Finch.logical_and((v25 >= v11[]),(v25 < v12[])),v25,Inf) + v28)
                                    end
                                end
                            end
                        end
                    end
                end
            end
        end
        for v29 = 1:v14
            v2[v29] <<min>>= v0[v29]
        end
        v13 .= false
        for v30 = 1:v14
            v13[] <<Finch.logical_or>>= ifelse(!isequal(v0[v30],Inf),!isequal(v2[v30],v1[v30]),false)
        end
        v10 .= false
        v10[] := v13[]
        return v1,v2,v0,v6,v10,v7,v4,v3,v8,v5
    end
end)

# block kernel 6
# arguments: #D_bucket#15997 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16006 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#15996 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#15995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #remaining#16007 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16012 :: FiberTensorFType(ElementLevelFType(fv=False)), ##bucket#16006_local#16236 :: FiberTensorFType(ElementLevelFType(fv=0)), ##start#15996_local#16239 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##delta#15995_local#16242 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##remaining#16007_local#16245 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #bucket#16006, #condition#16012, #delta#15995, #start#15996, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Scalar{Inf, Float64}(Inf)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = 1
    Finch.@finch_kernel function kernel_fdb13e1144c04ab28704bd7730346e3f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v8 .= 0
        v8[] := v1[]
        v9 .= Inf
        v9[] := v2[]
        v10 .= 0.0
        v10[] := v3[]
        v5 .= Inf
        for v16 = 1:v12
            v5[v16] <<Finch.initwrite(Inf)>>= v0[v16]
        end
        v8[] += 1
        v11 .= 0
        for v17 = 1:v12
            let v18 = v0[v17]
                v11[] += Finch.logical_and((v18 >= (v9[] + (v8[] * v10[]))),!isequal(v18,Inf))
            end
        end
        v7 .= false
        v7[] <<Finch.initwrite(false)>>= (v11[] > 0)
        v1 .= 0
        v1[] := v8[]
        return v1,v7,v3,v2,v5,v4
    end
end)

# block kernel 7
# arguments: #delta#15995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #start#15996 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#15999 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#16002 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16013 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#16014 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16021 :: FiberTensorFType(ElementLevelFType(fv=False)), ##delta#15995_local#16146 :: FiberTensorFType(ElementLevelFType(fv=0.0))
# produces: #G_H#16002, #G_L#15999, #bucket#16013, #condition#16021, #delta#15995, #start#15996, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = 1
        v11 = 1
    Finch.@finch_kernel function kernel_b8046439d7404d43b25c43c9f5fd1df9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v9 .= 0.0
        v9[] := v0[]
        v4 .= Inf
        v5 .= Inf
        for v17 = 1:v10
            for v18 = 1:v11
                let v19 = v1[v18,v17]
                    if !isequal(ifelse(iszero((v9[] <= v19)),v19,Inf),Inf)
                        v4[v18,v17] <<Finch.initwrite(Inf)>>= ifelse(iszero((v9[] <= v19)),v19,Inf)
                    end
                    if !isequal(ifelse((v9[] <= v19),v19,Inf),Inf)
                        v5[v18,v17] <<Finch.initwrite(Inf)>>= ifelse((v9[] <= v19),v19,Inf)
                    end
                end
            end
        end
        v6[] := 0
        v7[] := 1
        v8 .= false
        v8[] <<Finch.initwrite(false)>>= (v7[] > 0)
        return v5,v4,v6,v8,v0,v2,v3
    end
end)

# block kernel 8
# arguments: #start#15996 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#16013 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#15995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#16002 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#15999 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#16015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#15997 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #changed#16028 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#15997, #G_H#16002, #G_L#15999, #bucket#16013, #changed#16028, #delta#15995, #hi#16016, #lo#16015, #start#15996, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v10 = 1
    Finch.@finch_kernel function kernel_a499d777c78c4e22bb324243dbf24b0c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v6[] := (v0[] + (v1[] * v2[]))
        v7[] := (v0[] + ((v1[] + 1) * v2[]))
        v8 .= Inf
        for v16 = 1:v10
            v8[v16] <<Finch.initwrite(Inf)>>= v3[v16]
        end
        v9[] := true
        return v8,v4,v5,v1,v9,v2,v7,v6,v0,v3
    end
end)

# block kernel 9
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#16015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#15999 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#15997 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#16002 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16013 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#15995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#15996 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##D_bucket#15997_prev#16036 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#16017 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #changed#16028 :: FiberTensorFType(ElementLevelFType(fv=False)), ##lo#16015_local#16355 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##hi#16016_local#16358 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##changed#16028_local#16361 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#15997_prev#16036, #D_bucket#15997, #D_reached#16017, #G_H#16002, #G_L#15999, #bucket#16013, #changed#16028, #delta#15995, #hi#16016, #lo#16015, #start#15996
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v11 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{false, Bool}(false)
        v15 = 1
    Finch.@finch_kernel function kernel_5ae44c7025a74e279367855745cc4674(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v12 .= 0.0
        v12[] := v1[]
        v13 .= 0.0
        v13[] := v2[]
        v9 .= Inf
        v10 .= Inf
        for v23 = 1:v15
            let v24 = v0[v23]
                v9[v23] <<Finch.initwrite(Inf)>>= v24
                if !isequal(v24,Inf)
                    for v25 = 1:v15
                        let v26 = v3[v25,v23]
                            if !isequal((ifelse(Finch.logical_and((v24 >= v12[]),(v24 < v13[])),v24,Inf) + v26),Inf)
                                v10[v25] <<min>>= (ifelse(Finch.logical_and((v24 >= v12[]),(v24 < v13[])),v24,Inf) + v26)
                            end
                        end
                    end
                end
            end
        end
        for v27 = 1:v15
            v4[v27] <<min>>= v10[v27]
        end
        v14 .= false
        for v28 = 1:v15
            v14[] <<Finch.logical_or>>= ifelse(!isequal(v10[v28],Inf),!isequal(v4[v28],v0[v28]),false)
        end
        v11 .= false
        v11[] := v14[]
        return v9,v4,v10,v5,v3,v6,v11,v7,v2,v1,v8
    end
end)

# block kernel 10
# arguments: #D_reached#16017 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#15997_prev#16036 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#15997 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#16015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#15999 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#16002 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16013 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#15995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#15996 :: FiberTensorFType(ElementLevelFType(fv=inf)), #active#16037 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #changed#16028 :: FiberTensorFType(ElementLevelFType(fv=False)), ##lo#16015_local#16456 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##hi#16016_local#16459 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##changed#16028_local#16462 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#15997_prev#16036, #D_bucket#15997, #D_reached#16017, #G_H#16002, #G_L#15999, #bucket#16013, #changed#16028, #delta#15995, #hi#16016, #lo#16015, #start#15996
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v11 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{false, Bool}(false)
        v15 = 1
    Finch.@finch_kernel function kernel_1bf91d29cbf24070bee986cb52744a07(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v12 .= 0.0
        v12[] := v3[]
        v13 .= 0.0
        v13[] := v4[]
        v10 .= false
        for v23 = 1:v15
            let v24 = v2[v23]
                let v25 = v1[v23]
                    let v26 = v0[v23]
                        if !isequal(ifelse(!isequal(v26,Inf),!isequal(v25,v24),false),false)
                            v10[v23] <<Finch.initwrite(false)>>= ifelse(!isequal(v26,Inf),!isequal(v25,v24),false)
                        end
                    end
                end
            end
        end
        v0 .= Inf
        for v27 = 1:v15
            let v28 = v2[v27]
                let v29 = v10[v27]
                    if v29
                        v1[v27] := v28
                    end
                    if !isequal(v29,false)
                        if !isequal(v28,Inf)
                            for v30 = 1:v15
                                let v31 = v5[v30,v27]
                                    if !isequal((ifelse(v29,0,Inf) + ifelse(Finch.logical_and((v28 >= v12[]),(v28 < v13[])),v28,Inf) + v31),Inf)
                                        v0[v30] <<min>>= (ifelse(v29,0,Inf) + ifelse(Finch.logical_and((v28 >= v12[]),(v28 < v13[])),v28,Inf) + v31)
                                    end
                                end
                            end
                        end
                    end
                end
            end
        end
        for v32 = 1:v15
            v2[v32] <<min>>= v0[v32]
        end
        v14 .= false
        for v33 = 1:v15
            v14[] <<Finch.logical_or>>= ifelse(!isequal(v0[v33],Inf),!isequal(v2[v33],v1[v33]),false)
        end
        v11 .= false
        v11[] := v14[]
        return v1,v2,v0,v6,v5,v7,v11,v8,v4,v3,v9
    end
end)

# block kernel 11
# arguments: #D_bucket#15997 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#16015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#16002 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16013 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#15996 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#15995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#15999 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached_heavy#16019 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #remaining#16014 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16021 :: FiberTensorFType(ElementLevelFType(fv=False)), ##lo#16015_local#16400 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##hi#16016_local#16403 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##bucket#16013_local#16406 :: FiberTensorFType(ElementLevelFType(fv=0)), ##start#15996_local#16409 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##delta#15995_local#16412 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##remaining#16014_local#16415 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #G_H#16002, #G_L#15999, #bucket#16013, #condition#16021, #delta#15995, #start#15996, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v10 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = Finch.Scalar{Inf, Float64}(Inf)
        v16 = Finch.Scalar{0.0, Float64}(0.0)
        v17 = Finch.Scalar{0, Int64}(0)
        v18 = 1
    Finch.@finch_kernel function kernel_9006dc88619143b28db5d67323582ed9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v12 .= 0.0
        v12[] := v1[]
        v13 .= 0.0
        v13[] := v2[]
        v14 .= 0
        v14[] := v4[]
        v15 .= Inf
        v15[] := v5[]
        v16 .= 0.0
        v16[] := v6[]
        v8 .= Inf
        v9 .= Inf
        for v25 = 1:v18
            let v26 = v0[v25]
                v8[v25] <<Finch.initwrite(Inf)>>= v26
                if !isequal(v26,Inf)
                    for v27 = 1:v18
                        let v28 = v3[v27,v25]
                            if !isequal((ifelse(Finch.logical_and((v26 >= v12[]),(v26 < v13[])),v26,Inf) + v28),Inf)
                                v9[v27] <<min>>= (ifelse(Finch.logical_and((v26 >= v12[]),(v26 < v13[])),v26,Inf) + v28)
                            end
                        end
                    end
                end
            end
        end
        for v29 = 1:v18
            v8[v29] <<min>>= v9[v29]
        end
        v14[] += 1
        v17 .= 0
        for v30 = 1:v18
            let v31 = v8[v30]
                v17[] += Finch.logical_and((v31 >= (v15[] + (v14[] * v16[]))),!isequal(v31,Inf))
            end
        end
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= (v17[] > 0)
        v4 .= 0
        v4[] := v14[]
        return v3,v7,v4,v11,v6,v5,v8
    end
end)

# block kernel 12
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#16031 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #changed#16031, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
    Finch.@finch_kernel function kernel_c141d41f6b964598ae85503e60d55886(v0,v1,v2)
        v2[] := true
        return v2,v0,v1
    end
end)

# block kernel 13
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#16038 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #changed#16031 :: FiberTensorFType(ElementLevelFType(fv=False)), ##changed#16031_local#16485 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_prev#16038, #changed#16031, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v4 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = 1
    Finch.@finch_kernel function kernel_b59a67cc60c94fc6947a622cd48223a3(v0,v1,v2,v3,v4,v5,v6)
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
            v5[] <<Finch.logical_or>>= ifelse(!isequal(v3[v16],Inf),!isequal(v0[v16],v2[v16]),false)
        end
        v4 .= false
        v4[] := v5[]
        return v2,v4,v0,v3,v1
    end
end)

# block kernel 14
# arguments: D_new :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#16038 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16039 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #changed#16031 :: FiberTensorFType(ElementLevelFType(fv=False)), ##changed#16031_local#16512 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_prev#16038, #changed#16031, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v5 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = 1
    Finch.@finch_kernel function kernel_0d43202278e74123b8cc9af4253951be(v0,v1,v2,v3,v4,v5,v6,v7)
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
            v6[] <<Finch.logical_or>>= ifelse(!isequal(v0[v23],Inf),!isequal(v2[v23],v1[v23]),false)
        end
        v5 .= false
        v5[] := v6[]
        return v1,v5,v2,v0,v3
    end
end)

glam_alloc_1() = Finch.Tensor(Finch.ElementLevel(true, glam_buffer(Vector{Bool}(undef, 1))))
const GLAM_POOL_1 = glam_pool(typeof(glam_alloc_1()))
glam_alloc_2() = Finch.Tensor(Finch.ElementLevel(false, glam_buffer(Vector{Bool}(undef, 1))))
const GLAM_POOL_2 = glam_pool(typeof(glam_alloc_2()))
glam_alloc_3() = Finch.Tensor(Finch.ElementLevel(0.0, glam_buffer(Vector{Float64}(undef, 1))))
const GLAM_POOL_3 = glam_pool(typeof(glam_alloc_3()))
glam_alloc_4() = Finch.Tensor(Finch.ElementLevel(Inf, glam_buffer(Vector{Float64}(undef, 1))))
const GLAM_POOL_4 = glam_pool(typeof(glam_alloc_4()))
glam_alloc_5() = Finch.Tensor(Finch.ElementLevel(0, glam_buffer(Vector{Int64}(undef, 1))))
const GLAM_POOL_5 = glam_pool(typeof(glam_alloc_5()))
glam_alloc_6(d1) = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, glam_buffer(Vector{Float64}(undef, d1))), d1))
const GLAM_POOL_6 = glam_pool(typeof(glam_alloc_6(1)))
glam_alloc_7(d1) = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(Inf, glam_buffer(fill(Float64(Inf), d1))), d1, glam_index_buffer(zeros(Int64, 2)), glam_buffer(zeros(Bool, d1)), glam_index_buffer(Int64[])))
const GLAM_POOL_7 = glam_pool(typeof(glam_alloc_7(1)))
glam_alloc_8(d1) = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, glam_buffer(fill(Bool(false), d1))), d1, glam_index_buffer(zeros(Int64, 2)), glam_buffer(zeros(Bool, d1)), glam_index_buffer(Int64[])))
const GLAM_POOL_8 = glam_pool(typeof(glam_alloc_8(1)))
glam_alloc_9(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(Inf, glam_buffer(fill(Float64(Inf), 0))), d2, glam_index_buffer(zeros(Int64, d1 + 1)), glam_index_buffer(Int64[])), d1))
const GLAM_POOL_9 = glam_pool(typeof(glam_alloc_9(1, 1)))

function sssp(G, source)
    local nG0, D, _ok_16023, _condition_16024, __ok_16023_local_16061, _delta_15995, _start_15996, _ok_16005, _condition_16022, __delta_15995_local_16082, __start_15996_local_16085, __ok_16005_local_16088, _bucket_16006, _remaining_16007, _condition_16012, _lo_16008, _hi_16009, _D_bucket_15997, _changed_16025, __D_bucket_15997_prev_16034, _D_reached_16010, __lo_16008_local_16205, __hi_16009_local_16208, __changed_16025_local_16211, _active_16035, __lo_16008_local_16282, __hi_16009_local_16285, __changed_16025_local_16288, __bucket_16006_local_16236, __start_15996_local_16239, __delta_15995_local_16242, __remaining_16007_local_16245, _G_L_15999, _G_H_16002, _bucket_16013, _remaining_16014, _condition_16021, __delta_15995_local_16146, _lo_16015, _hi_16016, _changed_16028, __D_bucket_15997_prev_16036, _D_reached_16017, __lo_16015_local_16355, __hi_16016_local_16358, __changed_16028_local_16361, _active_16037, __lo_16015_local_16456, __hi_16016_local_16459, __changed_16028_local_16462, _D_reached_heavy_16019, __lo_16015_local_16400, __hi_16016_local_16403, __bucket_16013_local_16406, __start_15996_local_16409, __delta_15995_local_16412, __remaining_16014_local_16415, _changed_16031, _D_prev_16038, D_new, __changed_16031_local_16485, _active_16039, __changed_16031_local_16512
    glam_args = (G, source, )
    nG0 = glam_size(G, 0)
    D = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, glam_buffer(fill(Float64(Inf), Int(nG0[])))), Int(nG0[])))
    nG0 = glam_release!(nG0, glam_args)
    _ok_16023 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _condition_16024 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    __ok_16023_local_16061 = Finch.Scalar{true, Bool}(true)
    (_condition_16024, D, G, ) = kernel_1cc15de2d8e94ea98790c292a6adcbb0(D, source, G, _ok_16023, _condition_16024, __ok_16023_local_16061, finch_size(G, 0), finch_size(G, 1))
    __ok_16023_local_16061 = glam_release!(__ok_16023_local_16061, glam_args)
    _ok_16023 = glam_release!(_ok_16023, glam_args)
    if _condition_16024[]
        _condition_16024 = glam_release!(_condition_16024, glam_args)
        _delta_15995 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        _start_15996 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _ok_16005 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        _condition_16022 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        __delta_15995_local_16082 = Finch.Scalar{0.0, Float64}(0.0)
        __start_15996_local_16085 = Finch.Scalar{Inf, Float64}(Inf)
        __ok_16005_local_16088 = Finch.Scalar{true, Bool}(true)
        (_condition_16022, _delta_15995, _start_15996, D, G, ) = kernel_bb7a03aee1fd410d9ceb50a625999051(D, G, _delta_15995, _start_15996, _ok_16005, _condition_16022, __delta_15995_local_16082, __start_15996_local_16085, __ok_16005_local_16088, finch_size(D, 0), finch_size(G, 0), finch_size(G, 1))
        __delta_15995_local_16082 = glam_release!(__delta_15995_local_16082, glam_args)
        __ok_16005_local_16088 = glam_release!(__ok_16005_local_16088, glam_args)
        __start_15996_local_16085 = glam_release!(__start_15996_local_16085, glam_args)
        _ok_16005 = glam_release!(_ok_16005, glam_args)
        if _condition_16022[]
            _condition_16022 = glam_release!(_condition_16022, glam_args)
            _bucket_16006 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _remaining_16007 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _condition_16012 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (_bucket_16006, _condition_16012, _delta_15995, _start_15996, D, G, ) = kernel_36478c8e7b9242fa8a6e45a462e3c0ee(_delta_15995, _start_15996, D, G, _bucket_16006, _remaining_16007, _condition_16012)
            _remaining_16007 = glam_release!(_remaining_16007, glam_args)
            while _condition_16012[]
                _condition_16012 = glam_release!(_condition_16012, glam_args)
                _lo_16008 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _hi_16009 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _D_bucket_15997 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                _changed_16025 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (_D_bucket_15997, _bucket_16006, _changed_16025, _delta_15995, _hi_16009, _lo_16008, _start_15996, D, G, ) = kernel_ec0f033abcce4347a4882e5ecb9640fd(_start_15996, _bucket_16006, _delta_15995, D, G, _lo_16008, _hi_16009, _D_bucket_15997, _changed_16025, finch_size(D, 0))
                while _changed_16025[]
                    _changed_16025 = glam_release!(_changed_16025, glam_args)
                    __D_bucket_15997_prev_16034 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                    _D_reached_16010 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), ))
                    _changed_16025 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __lo_16008_local_16205 = Finch.Scalar{0.0, Float64}(0.0)
                    __hi_16009_local_16208 = Finch.Scalar{0.0, Float64}(0.0)
                    __changed_16025_local_16211 = Finch.Scalar{false, Bool}(false)
                    (__D_bucket_15997_prev_16034, _D_bucket_15997, _D_reached_16010, _bucket_16006, _changed_16025, _delta_15995, _hi_16009, _lo_16008, _start_15996, G, ) = kernel_b3211826d6c843089f907814632bb7f2(D, _lo_16008, _hi_16009, G, _D_bucket_15997, _bucket_16006, _delta_15995, _start_15996, __D_bucket_15997_prev_16034, _D_reached_16010, _changed_16025, __lo_16008_local_16205, __hi_16009_local_16208, __changed_16025_local_16211, finch_size(D, 0))
                    __changed_16025_local_16211 = glam_release!(__changed_16025_local_16211, glam_args)
                    __hi_16009_local_16208 = glam_release!(__hi_16009_local_16208, glam_args)
                    __lo_16008_local_16205 = glam_release!(__lo_16008_local_16205, glam_args)
                    D = glam_release!(D, glam_args)
                    while _changed_16025[]
                        _changed_16025 = glam_release!(_changed_16025, glam_args)
                        _active_16035 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_D_reached_16010, 0), ))
                        _changed_16025 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __lo_16008_local_16282 = Finch.Scalar{0.0, Float64}(0.0)
                        __hi_16009_local_16285 = Finch.Scalar{0.0, Float64}(0.0)
                        __changed_16025_local_16288 = Finch.Scalar{false, Bool}(false)
                        (__D_bucket_15997_prev_16034, _D_bucket_15997, _D_reached_16010, _bucket_16006, _changed_16025, _delta_15995, _hi_16009, _lo_16008, _start_15996, G, ) = kernel_bcdc0242dc474fbaa39e6694d8a7fa49(_D_reached_16010, __D_bucket_15997_prev_16034, _D_bucket_15997, _lo_16008, _hi_16009, G, _bucket_16006, _delta_15995, _start_15996, _active_16035, _changed_16025, __lo_16008_local_16282, __hi_16009_local_16285, __changed_16025_local_16288, finch_size(_D_reached_16010, 0))
                        __changed_16025_local_16288 = glam_release!(__changed_16025_local_16288, glam_args)
                        __hi_16009_local_16285 = glam_release!(__hi_16009_local_16285, glam_args)
                        __lo_16008_local_16282 = glam_release!(__lo_16008_local_16282, glam_args)
                        _active_16035 = glam_release!(_active_16035, glam_args)
                    end
                    _changed_16025 = glam_release!(_changed_16025, glam_args)
                    break
                end
                _changed_16025 = glam_release!(_changed_16025, glam_args)
                D = glam_release!(D, glam_args)
                D = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_15997, 0), ))
                _remaining_16007 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                _condition_16012 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                __bucket_16006_local_16236 = Finch.Scalar{0, Int64}(0)
                __start_15996_local_16239 = Finch.Scalar{Inf, Float64}(Inf)
                __delta_15995_local_16242 = Finch.Scalar{0.0, Float64}(0.0)
                __remaining_16007_local_16245 = Finch.Scalar{0, Int64}(0)
                (_bucket_16006, _condition_16012, _delta_15995, _start_15996, D, G, ) = kernel_fdb13e1144c04ab28704bd7730346e3f(_D_bucket_15997, _bucket_16006, _start_15996, _delta_15995, G, D, _remaining_16007, _condition_16012, __bucket_16006_local_16236, __start_15996_local_16239, __delta_15995_local_16242, __remaining_16007_local_16245, finch_size(_D_bucket_15997, 0))
                __bucket_16006_local_16236 = glam_release!(__bucket_16006_local_16236, glam_args)
                __delta_15995_local_16242 = glam_release!(__delta_15995_local_16242, glam_args)
                __remaining_16007_local_16245 = glam_release!(__remaining_16007_local_16245, glam_args)
                __start_15996_local_16239 = glam_release!(__start_15996_local_16239, glam_args)
                _D_bucket_15997 = glam_release!(_D_bucket_15997, glam_args)
                _hi_16009 = glam_release!(_hi_16009, glam_args)
                _lo_16008 = glam_release!(_lo_16008, glam_args)
                _remaining_16007 = glam_release!(_remaining_16007, glam_args)
            end
            _condition_16012 = glam_release!(_condition_16012, glam_args)
            _bucket_16006 = glam_release!(_bucket_16006, glam_args)
            _delta_15995 = glam_release!(_delta_15995, glam_args)
            _start_15996 = glam_release!(_start_15996, glam_args)
        else
            _condition_16022 = glam_release!(_condition_16022, glam_args)
            _G_L_15999 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(G, 0), finch_size(G, 1), ))
            _G_H_16002 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(G, 0), finch_size(G, 1), ))
            _bucket_16013 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _remaining_16014 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _condition_16021 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            __delta_15995_local_16146 = Finch.Scalar{0.0, Float64}(0.0)
            (_G_H_16002, _G_L_15999, _bucket_16013, _condition_16021, _delta_15995, _start_15996, D, ) = kernel_b8046439d7404d43b25c43c9f5fd1df9(_delta_15995, G, _start_15996, D, _G_L_15999, _G_H_16002, _bucket_16013, _remaining_16014, _condition_16021, __delta_15995_local_16146, finch_size(G, 0), finch_size(G, 1))
            __delta_15995_local_16146 = glam_release!(__delta_15995_local_16146, glam_args)
            _remaining_16014 = glam_release!(_remaining_16014, glam_args)
            while _condition_16021[]
                _condition_16021 = glam_release!(_condition_16021, glam_args)
                _lo_16015 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _hi_16016 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _D_bucket_15997 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                _changed_16028 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (_D_bucket_15997, _G_H_16002, _G_L_15999, _bucket_16013, _changed_16028, _delta_15995, _hi_16016, _lo_16015, _start_15996, D, ) = kernel_a499d777c78c4e22bb324243dbf24b0c(_start_15996, _bucket_16013, _delta_15995, D, _G_H_16002, _G_L_15999, _lo_16015, _hi_16016, _D_bucket_15997, _changed_16028, finch_size(D, 0))
                while _changed_16028[]
                    _changed_16028 = glam_release!(_changed_16028, glam_args)
                    __D_bucket_15997_prev_16036 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                    _D_reached_16017 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), ))
                    _changed_16028 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __lo_16015_local_16355 = Finch.Scalar{0.0, Float64}(0.0)
                    __hi_16016_local_16358 = Finch.Scalar{0.0, Float64}(0.0)
                    __changed_16028_local_16361 = Finch.Scalar{false, Bool}(false)
                    (__D_bucket_15997_prev_16036, _D_bucket_15997, _D_reached_16017, _G_H_16002, _G_L_15999, _bucket_16013, _changed_16028, _delta_15995, _hi_16016, _lo_16015, _start_15996, ) = kernel_5ae44c7025a74e279367855745cc4674(D, _lo_16015, _hi_16016, _G_L_15999, _D_bucket_15997, _G_H_16002, _bucket_16013, _delta_15995, _start_15996, __D_bucket_15997_prev_16036, _D_reached_16017, _changed_16028, __lo_16015_local_16355, __hi_16016_local_16358, __changed_16028_local_16361, finch_size(D, 0))
                    __changed_16028_local_16361 = glam_release!(__changed_16028_local_16361, glam_args)
                    __hi_16016_local_16358 = glam_release!(__hi_16016_local_16358, glam_args)
                    __lo_16015_local_16355 = glam_release!(__lo_16015_local_16355, glam_args)
                    D = glam_release!(D, glam_args)
                    while _changed_16028[]
                        _changed_16028 = glam_release!(_changed_16028, glam_args)
                        _active_16037 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_D_reached_16017, 0), ))
                        _changed_16028 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __lo_16015_local_16456 = Finch.Scalar{0.0, Float64}(0.0)
                        __hi_16016_local_16459 = Finch.Scalar{0.0, Float64}(0.0)
                        __changed_16028_local_16462 = Finch.Scalar{false, Bool}(false)
                        (__D_bucket_15997_prev_16036, _D_bucket_15997, _D_reached_16017, _G_H_16002, _G_L_15999, _bucket_16013, _changed_16028, _delta_15995, _hi_16016, _lo_16015, _start_15996, ) = kernel_1bf91d29cbf24070bee986cb52744a07(_D_reached_16017, __D_bucket_15997_prev_16036, _D_bucket_15997, _lo_16015, _hi_16016, _G_L_15999, _G_H_16002, _bucket_16013, _delta_15995, _start_15996, _active_16037, _changed_16028, __lo_16015_local_16456, __hi_16016_local_16459, __changed_16028_local_16462, finch_size(_D_reached_16017, 0))
                        __changed_16028_local_16462 = glam_release!(__changed_16028_local_16462, glam_args)
                        __hi_16016_local_16459 = glam_release!(__hi_16016_local_16459, glam_args)
                        __lo_16015_local_16456 = glam_release!(__lo_16015_local_16456, glam_args)
                        _active_16037 = glam_release!(_active_16037, glam_args)
                    end
                    _changed_16028 = glam_release!(_changed_16028, glam_args)
                    break
                end
                _changed_16028 = glam_release!(_changed_16028, glam_args)
                D = glam_release!(D, glam_args)
                D = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_15997, 0), ))
                _D_reached_heavy_16019 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_15997, 0), ))
                _remaining_16014 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                _condition_16021 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                __lo_16015_local_16400 = Finch.Scalar{0.0, Float64}(0.0)
                __hi_16016_local_16403 = Finch.Scalar{0.0, Float64}(0.0)
                __bucket_16013_local_16406 = Finch.Scalar{0, Int64}(0)
                __start_15996_local_16409 = Finch.Scalar{Inf, Float64}(Inf)
                __delta_15995_local_16412 = Finch.Scalar{0.0, Float64}(0.0)
                __remaining_16014_local_16415 = Finch.Scalar{0, Int64}(0)
                (_G_H_16002, _G_L_15999, _bucket_16013, _condition_16021, _delta_15995, _start_15996, D, ) = kernel_9006dc88619143b28db5d67323582ed9(_D_bucket_15997, _lo_16015, _hi_16016, _G_H_16002, _bucket_16013, _start_15996, _delta_15995, _G_L_15999, D, _D_reached_heavy_16019, _remaining_16014, _condition_16021, __lo_16015_local_16400, __hi_16016_local_16403, __bucket_16013_local_16406, __start_15996_local_16409, __delta_15995_local_16412, __remaining_16014_local_16415, finch_size(_D_bucket_15997, 0))
                __bucket_16013_local_16406 = glam_release!(__bucket_16013_local_16406, glam_args)
                __delta_15995_local_16412 = glam_release!(__delta_15995_local_16412, glam_args)
                __hi_16016_local_16403 = glam_release!(__hi_16016_local_16403, glam_args)
                __lo_16015_local_16400 = glam_release!(__lo_16015_local_16400, glam_args)
                __remaining_16014_local_16415 = glam_release!(__remaining_16014_local_16415, glam_args)
                __start_15996_local_16409 = glam_release!(__start_15996_local_16409, glam_args)
                _D_bucket_15997 = glam_release!(_D_bucket_15997, glam_args)
                _D_reached_heavy_16019 = glam_release!(_D_reached_heavy_16019, glam_args)
                _hi_16016 = glam_release!(_hi_16016, glam_args)
                _lo_16015 = glam_release!(_lo_16015, glam_args)
                _remaining_16014 = glam_release!(_remaining_16014, glam_args)
            end
            _condition_16021 = glam_release!(_condition_16021, glam_args)
            _G_H_16002 = glam_release!(_G_H_16002, glam_args)
            _G_L_15999 = glam_release!(_G_L_15999, glam_args)
            _bucket_16013 = glam_release!(_bucket_16013, glam_args)
            _delta_15995 = glam_release!(_delta_15995, glam_args)
            _start_15996 = glam_release!(_start_15996, glam_args)
        end
    else
        _condition_16024 = glam_release!(_condition_16024, glam_args)
        _changed_16031 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (_changed_16031, D, G, ) = kernel_c141d41f6b964598ae85503e60d55886(D, G, _changed_16031)
        while _changed_16031[]
            _changed_16031 = glam_release!(_changed_16031, glam_args)
            _D_prev_16038 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
            D_new = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), ))
            _changed_16031 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            __changed_16031_local_16485 = Finch.Scalar{false, Bool}(false)
            (_D_prev_16038, _changed_16031, D, D_new, G, ) = kernel_b59a67cc60c94fc6947a622cd48223a3(D, G, _D_prev_16038, D_new, _changed_16031, __changed_16031_local_16485, finch_size(D, 0))
            __changed_16031_local_16485 = glam_release!(__changed_16031_local_16485, glam_args)
            while _changed_16031[]
                _changed_16031 = glam_release!(_changed_16031, glam_args)
                _active_16039 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(D_new, 0), ))
                _changed_16031 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                __changed_16031_local_16512 = Finch.Scalar{false, Bool}(false)
                (_D_prev_16038, _changed_16031, D, D_new, G, ) = kernel_0d43202278e74123b8cc9af4253951be(D_new, _D_prev_16038, D, G, _active_16039, _changed_16031, __changed_16031_local_16512, finch_size(D_new, 0))
                __changed_16031_local_16512 = glam_release!(__changed_16031_local_16512, glam_args)
                _active_16039 = glam_release!(_active_16039, glam_args)
            end
            _changed_16031 = glam_release!(_changed_16031, glam_args)
            break
        end
        _changed_16031 = glam_release!(_changed_16031, glam_args)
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
