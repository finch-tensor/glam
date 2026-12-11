module Glam_multi_source_sssp

using Finch
import ..FinchInterop

const GLAM_ARG_NAMES = ("G", "S", )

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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #ok#16728 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#16729 :: FiberTensorFType(ElementLevelFType(fv=False)), ##ok#16728_local#16762 :: FiberTensorFType(ElementLevelFType(fv=True))
# produces: #condition#16729, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(true, FinchInterop.Buffer(Bool[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v5 = Finch.Scalar{true, Bool}(true)
        v6 = 1
        v7 = 1
        v8 = 1
        v9 = 1
    Finch.@finch_kernel function kernel_112c53a71d754a11bd69fbb3bbfd0347(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v2 .= Inf
        for v12 = 1:v6
            for v13 = 1:v7
                v2[v13,v12] <<Finch.initwrite(Inf)>>= ifelse(v0[v13,v12],0.0,Inf)
            end
        end
        v5 .= true
        for v14 = 1:v8
            for v15 = 1:v9
                v5[] <<Finch.logical_and>>= (0 <= v1[v15,v14])
            end
        end
        v4 .= false
        v4[] <<Finch.initwrite(false)>>= v5[]
        return v4,v2,v1
    end
end)

# block kernel 1
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#16696 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16697 :: FiberTensorFType(ElementLevelFType(fv=inf)), #ok#16707 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#16727 :: FiberTensorFType(ElementLevelFType(fv=False)), ##delta#16696_local#16785 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##start#16697_local#16788 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##ok#16707_local#16791 :: FiberTensorFType(ElementLevelFType(fv=True))
# produces: #condition#16727, #delta#16696, #start#16697, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1), 1))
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
        v12 = 1
    Finch.@finch_kernel function kernel_a657be0be4e745d08118c05c787d971d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v6 .= 0.0
        v6[] := v2[]
        v6[] := 2.0
        v7 .= Inf
        for v13 = 1:v9
            for v14 = 1:v10
                v7[] <<min>>= v0[v14,v13]
            end
        end
        v8 .= true
        for v15 = 1:v11
            for v16 = 1:v12
                let v17 = v1[v16,v15]
                    v8[] <<Finch.logical_and>>= Finch.logical_or(isequal(v17,Inf),iszero((v6[] <= v17)))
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
# arguments: #delta#16696 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16697 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16708 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#16709 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16715 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #bucket#16708, #condition#16715, #delta#16696, #start#16697, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
    Finch.@finch_kernel function kernel_f0704ee1da12406c9b8a4d25a77a75cb(v0,v1,v2,v3,v4,v5,v6)
        v4[] := 0
        v5[] := 1
        v6 .= false
        v6[] <<Finch.initwrite(false)>>= (v5[] > 0)
        return v4,v6,v0,v1,v2,v3
    end
end)

# block kernel 3
# arguments: #start#16697 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#16708 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16696 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#16710 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16711 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#16698 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #changed#16730 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#16698, #bucket#16708, #changed#16730, #delta#16696, #hi#16711, #lo#16710, #start#16697, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v9 = 1
        v10 = 1
    Finch.@finch_kernel function kernel_0ffc94da18d64941ba75db2a09505767(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v5[] := (v0[] + (v1[] * v2[]))
        v6[] := (v0[] + ((v1[] + 1) * v2[]))
        v7 .= Inf
        for v15 = 1:v9
            for v16 = 1:v10
                v7[v16,v15] <<Finch.initwrite(Inf)>>= v3[v16,v15]
            end
        end
        v8[] := true
        return v7,v1,v8,v2,v6,v5,v0,v4
    end
end)

# block kernel 4
# arguments: #D_bucket#16698 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#16710 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16711 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16708 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16696 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16697 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##D_bucket#16698_prev#16731 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#16712 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #changed#16730 :: FiberTensorFType(ElementLevelFType(fv=False)), ##lo#16710_local#16918 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##hi#16711_local#16921 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##changed#16730_local#16924 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#16698, #bucket#16708, #changed#16730, #delta#16696, #hi#16711, #lo#16710, #start#16697, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{false, Bool}(false)
        v13 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_993f161bfb8849afa4d98b5d8728bb65(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v10 .= 0.0
        v10[] := v1[]
        v11 .= 0.0
        v11[] := v2[]
        v7 .= Inf
        v8 .= Inf
        for v21 = 1:v13
            for v22 = 1:v14
                let v23 = v0[v22,v21]
                    v7[v22,v21] <<Finch.initwrite(Inf)>>= v23
                    if !isequal(v23,Inf)
                        for v24 = 1:v14
                            let v25 = v3[v24,v22]
                                if !isequal((ifelse(Finch.logical_and((v23 >= v10[]),(v23 < v11[])),v23,Inf) + v25),Inf)
                                    v8[v24,v21] <<min>>= (ifelse(Finch.logical_and((v23 >= v10[]),(v23 < v11[])),v23,Inf) + v25)
                                end
                            end
                        end
                    end
                end
            end
        end
        for v26 = 1:v13
            for v27 = 1:v14
                v0[v27,v26] <<min>>= v8[v27,v26]
            end
        end
        v12 .= false
        for v28 = 1:v13
            for v29 = 1:v14
                v12[] <<Finch.logical_or>>= !isequal(v0[v29,v28],v7[v29,v28])
            end
        end
        v9 .= false
        v9[] := v12[]
        return v0,v4,v9,v5,v2,v1,v6,v3
    end
end)

# block kernel 5
# arguments: #D_bucket#16698 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#16708 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#16697 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#16696 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #remaining#16709 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16715 :: FiberTensorFType(ElementLevelFType(fv=False)), ##bucket#16708_local#16953 :: FiberTensorFType(ElementLevelFType(fv=0)), ##start#16697_local#16956 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##delta#16696_local#16959 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##remaining#16709_local#16962 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #bucket#16708, #condition#16715, #delta#16696, #start#16697, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Scalar{Inf, Float64}(Inf)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_386c135d04b041c08eaabddb89df653f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v8 .= 0
        v8[] := v1[]
        v9 .= Inf
        v9[] := v2[]
        v10 .= 0.0
        v10[] := v3[]
        v5 .= Inf
        for v18 = 1:v12
            for v19 = 1:v13
                v5[v19,v18] <<Finch.initwrite(Inf)>>= v0[v19,v18]
            end
        end
        v8[] += 1
        v11 .= 0
        for v20 = 1:v12
            for v21 = 1:v13
                let v22 = v0[v21,v20]
                    v11[] += Finch.logical_and((v22 >= (v9[] + (v8[] * v10[]))),!isequal(v22,Inf))
                end
            end
        end
        v7 .= false
        v7[] <<Finch.initwrite(false)>>= (v11[] > 0)
        v1 .= 0
        v1[] := v8[]
        return v1,v7,v3,v2,v5,v4
    end
end)

# block kernel 6
# arguments: #delta#16696 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #start#16697 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#16701 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#16704 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16716 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#16717 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16726 :: FiberTensorFType(ElementLevelFType(fv=False)), ##delta#16696_local#16852 :: FiberTensorFType(ElementLevelFType(fv=0.0))
# produces: #G_H#16704, #G_L#16701, #bucket#16716, #condition#16726, #delta#16696, #start#16697, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = 1
        v11 = 1
    Finch.@finch_kernel function kernel_092a593b2aaf4531b775542088baa7f4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v9 .= 0.0
        v9[] := v0[]
        v4 .= Inf
        v5 .= Inf
        for v18 = 1:v10
            for v19 = 1:v11
                let v20 = v1[v19,v18]
                    if !isequal(ifelse(iszero((v9[] <= v20)),v20,Inf),Inf)
                        v4[v19,v18] <<Finch.initwrite(Inf)>>= ifelse(iszero((v9[] <= v20)),v20,Inf)
                    end
                    if !isequal(ifelse((v9[] <= v20),v20,Inf),Inf)
                        v5[v19,v18] <<Finch.initwrite(Inf)>>= ifelse((v9[] <= v20),v20,Inf)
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

# block kernel 7
# arguments: #start#16697 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#16716 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16696 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#16704 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16701 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#16718 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16719 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#16698 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #changed#16734 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#16698, #G_H#16704, #G_L#16701, #bucket#16716, #changed#16734, #delta#16696, #hi#16719, #lo#16718, #start#16697
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v10 = 1
        v11 = 1
    Finch.@finch_kernel function kernel_83172e3982ed45a0b727829cb69173f0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v6[] := (v0[] + (v1[] * v2[]))
        v7[] := (v0[] + ((v1[] + 1) * v2[]))
        v8 .= Inf
        for v18 = 1:v10
            for v19 = 1:v11
                v8[v19,v18] <<Finch.initwrite(Inf)>>= v3[v19,v18]
            end
        end
        v9[] := true
        return v8,v4,v5,v1,v9,v2,v7,v6,v0
    end
end)

# block kernel 8
# arguments: #D_bucket#16698 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#16718 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16719 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#16701 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#16704 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16716 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16696 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16697 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##D_bucket#16698_prev#16735 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#16720 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #changed#16734 :: FiberTensorFType(ElementLevelFType(fv=False)), ##lo#16718_local#17036 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##hi#16719_local#17039 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##changed#16734_local#17042 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#16698, #G_H#16704, #G_L#16701, #bucket#16716, #changed#16734, #delta#16696, #hi#16719, #lo#16718, #start#16697
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{false, Bool}(false)
        v14 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_62ab5133aef64a218a7c069ad6446795(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v11 .= 0.0
        v11[] := v1[]
        v12 .= 0.0
        v12[] := v2[]
        v8 .= Inf
        v9 .= Inf
        for v24 = 1:v14
            for v25 = 1:v15
                let v26 = v0[v25,v24]
                    v8[v25,v24] <<Finch.initwrite(Inf)>>= v26
                    if !isequal(v26,Inf)
                        for v27 = 1:v15
                            let v28 = v3[v27,v25]
                                if !isequal((ifelse(Finch.logical_and((v26 >= v11[]),(v26 < v12[])),v26,Inf) + v28),Inf)
                                    v9[v27,v24] <<min>>= (ifelse(Finch.logical_and((v26 >= v11[]),(v26 < v12[])),v26,Inf) + v28)
                                end
                            end
                        end
                    end
                end
            end
        end
        for v29 = 1:v14
            for v30 = 1:v15
                v0[v30,v29] <<min>>= v9[v30,v29]
            end
        end
        v13 .= false
        for v31 = 1:v14
            for v32 = 1:v15
                v13[] <<Finch.logical_or>>= !isequal(v0[v32,v31],v8[v32,v31])
            end
        end
        v10 .= false
        v10[] := v13[]
        return v0,v4,v3,v5,v10,v6,v2,v1,v7
    end
end)

# block kernel 9
# arguments: #D_bucket#16698 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#16718 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16719 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#16704 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16716 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#16697 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#16696 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#16701 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#16723 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #remaining#16717 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16726 :: FiberTensorFType(ElementLevelFType(fv=False)), ##lo#16718_local#17088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##hi#16719_local#17091 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##bucket#16716_local#17094 :: FiberTensorFType(ElementLevelFType(fv=0)), ##start#16697_local#17097 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##delta#16696_local#17100 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##remaining#16717_local#17103 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #G_H#16704, #G_L#16701, #bucket#16716, #condition#16726, #delta#16696, #start#16697, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = Finch.Scalar{Inf, Float64}(Inf)
        v16 = Finch.Scalar{0.0, Float64}(0.0)
        v17 = Finch.Scalar{0, Int64}(0)
        v18 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_85bf660b66c1471ba75fe32340e0ad1a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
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
        for v28 = 1:v18
            for v29 = 1:v19
                let v30 = v0[v29,v28]
                    v8[v29,v28] <<Finch.initwrite(Inf)>>= v30
                    if !isequal(v30,Inf)
                        for v31 = 1:v19
                            let v32 = v3[v31,v29]
                                if !isequal((ifelse(Finch.logical_and((v30 >= v12[]),(v30 < v13[])),v30,Inf) + v32),Inf)
                                    v9[v31,v28] <<min>>= (ifelse(Finch.logical_and((v30 >= v12[]),(v30 < v13[])),v30,Inf) + v32)
                                end
                            end
                        end
                    end
                end
            end
        end
        for v33 = 1:v18
            for v34 = 1:v19
                v8[v34,v33] <<min>>= v9[v34,v33]
            end
        end
        v14[] += 1
        v17 .= 0
        for v35 = 1:v18
            for v36 = 1:v19
                let v37 = v8[v36,v35]
                    v17[] += Finch.logical_and((v37 >= (v15[] + (v14[] * v16[]))),!isequal(v37,Inf))
                end
            end
        end
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= (v17[] > 0)
        v4 .= 0
        v4[] := v14[]
        return v3,v7,v4,v11,v6,v5,v8
    end
end)

# block kernel 10
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#16738 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #changed#16738, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
    Finch.@finch_kernel function kernel_f7f862a32e3a41c7b6819219a36c9acc(v0,v1,v2)
        v2[] := true
        return v2,v0,v1
    end
end)

# block kernel 11
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#16739 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #changed#16738 :: FiberTensorFType(ElementLevelFType(fv=False)), ##changed#16738_local#17133 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #changed#16738, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = 1
        v7 = 1
    Finch.@finch_kernel function kernel_79da7758ace74ac8a8e1f459a73490e6(v0,v1,v2,v3,v4,v5,v6,v7)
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
                v5[] <<Finch.logical_or>>= !isequal(v0[v21,v20],v2[v21,v20])
            end
        end
        v4 .= false
        v4[] := v5[]
        return v4,v0,v1
    end
end)

glam_alloc_1(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, glam_buffer(Vector{Float64}(undef, d1 * d2))), d2), d1))
const GLAM_POOL_1 = glam_pool(typeof(glam_alloc_1(1, 1)))
glam_alloc_2() = Finch.Tensor(Finch.ElementLevel(true, glam_buffer(Vector{Bool}(undef, 1))))
const GLAM_POOL_2 = glam_pool(typeof(glam_alloc_2()))
glam_alloc_3() = Finch.Tensor(Finch.ElementLevel(false, glam_buffer(Vector{Bool}(undef, 1))))
const GLAM_POOL_3 = glam_pool(typeof(glam_alloc_3()))
glam_alloc_4() = Finch.Tensor(Finch.ElementLevel(0.0, glam_buffer(Vector{Float64}(undef, 1))))
const GLAM_POOL_4 = glam_pool(typeof(glam_alloc_4()))
glam_alloc_5() = Finch.Tensor(Finch.ElementLevel(Inf, glam_buffer(Vector{Float64}(undef, 1))))
const GLAM_POOL_5 = glam_pool(typeof(glam_alloc_5()))
glam_alloc_6() = Finch.Tensor(Finch.ElementLevel(0, glam_buffer(Vector{Int64}(undef, 1))))
const GLAM_POOL_6 = glam_pool(typeof(glam_alloc_6()))
glam_alloc_7(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(Inf, glam_buffer(fill(Float64(Inf), d1 * d2))), d2, glam_index_buffer(zeros(Int64, d1 + 1)), glam_buffer(zeros(Bool, d1 * d2)), glam_index_buffer(Int64[])), d1))
const GLAM_POOL_7 = glam_pool(typeof(glam_alloc_7(1, 1)))
glam_alloc_8(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(Inf, glam_buffer(fill(Float64(Inf), 0))), d2, glam_index_buffer(zeros(Int64, d1 + 1)), glam_index_buffer(Int64[])), d1))
const GLAM_POOL_8 = glam_pool(typeof(glam_alloc_8(1, 1)))

function multi_source_sssp(G, S)
    local D, _ok_16728, _condition_16729, __ok_16728_local_16762, _delta_16696, _start_16697, _ok_16707, _condition_16727, __delta_16696_local_16785, __start_16697_local_16788, __ok_16707_local_16791, _bucket_16708, _remaining_16709, _condition_16715, _lo_16710, _hi_16711, _D_bucket_16698, _changed_16730, __D_bucket_16698_prev_16731, _D_reached_16712, __lo_16710_local_16918, __hi_16711_local_16921, __changed_16730_local_16924, __bucket_16708_local_16953, __start_16697_local_16956, __delta_16696_local_16959, __remaining_16709_local_16962, _G_L_16701, _G_H_16704, _bucket_16716, _remaining_16717, _condition_16726, __delta_16696_local_16852, _lo_16718, _hi_16719, _changed_16734, __D_bucket_16698_prev_16735, _D_reached_16720, __lo_16718_local_17036, __hi_16719_local_17039, __changed_16734_local_17042, _D_reached_heavy_16723, __lo_16718_local_17088, __hi_16719_local_17091, __bucket_16716_local_17094, __start_16697_local_17097, __delta_16696_local_17100, __remaining_16717_local_17103, _changed_16738, _D_prev_16739, D_new, __changed_16738_local_17133
    glam_args = (G, S, )
    D = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(S, 0), finch_size(S, 1), ))
    _ok_16728 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _condition_16729 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    __ok_16728_local_16762 = Finch.Scalar{true, Bool}(true)
    (_condition_16729, D, G, ) = kernel_112c53a71d754a11bd69fbb3bbfd0347(S, G, D, _ok_16728, _condition_16729, __ok_16728_local_16762, finch_size(S, 0), finch_size(S, 1), finch_size(G, 0), finch_size(G, 1))
    __ok_16728_local_16762 = glam_release!(__ok_16728_local_16762, glam_args)
    _ok_16728 = glam_release!(_ok_16728, glam_args)
    if _condition_16729[]
        _condition_16729 = glam_release!(_condition_16729, glam_args)
        _delta_16696 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _start_16697 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
        _ok_16707 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _condition_16727 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        __delta_16696_local_16785 = Finch.Scalar{0.0, Float64}(0.0)
        __start_16697_local_16788 = Finch.Scalar{Inf, Float64}(Inf)
        __ok_16707_local_16791 = Finch.Scalar{true, Bool}(true)
        (_condition_16727, _delta_16696, _start_16697, D, G, ) = kernel_a657be0be4e745d08118c05c787d971d(D, G, _delta_16696, _start_16697, _ok_16707, _condition_16727, __delta_16696_local_16785, __start_16697_local_16788, __ok_16707_local_16791, finch_size(D, 0), finch_size(D, 1), finch_size(G, 0), finch_size(G, 1))
        __delta_16696_local_16785 = glam_release!(__delta_16696_local_16785, glam_args)
        __ok_16707_local_16791 = glam_release!(__ok_16707_local_16791, glam_args)
        __start_16697_local_16788 = glam_release!(__start_16697_local_16788, glam_args)
        _ok_16707 = glam_release!(_ok_16707, glam_args)
        if _condition_16727[]
            _condition_16727 = glam_release!(_condition_16727, glam_args)
            _bucket_16708 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _remaining_16709 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _condition_16715 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_bucket_16708, _condition_16715, _delta_16696, _start_16697, D, G, ) = kernel_f0704ee1da12406c9b8a4d25a77a75cb(_delta_16696, _start_16697, D, G, _bucket_16708, _remaining_16709, _condition_16715)
            _remaining_16709 = glam_release!(_remaining_16709, glam_args)
            while _condition_16715[]
                _condition_16715 = glam_release!(_condition_16715, glam_args)
                _lo_16710 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_16711 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _D_bucket_16698 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                _changed_16730 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_D_bucket_16698, _bucket_16708, _changed_16730, _delta_16696, _hi_16711, _lo_16710, _start_16697, G, ) = kernel_0ffc94da18d64941ba75db2a09505767(_start_16697, _bucket_16708, _delta_16696, D, G, _lo_16710, _hi_16711, _D_bucket_16698, _changed_16730, finch_size(D, 0), finch_size(D, 1))
                D = glam_release!(D, glam_args)
                while _changed_16730[]
                    _changed_16730 = glam_release!(_changed_16730, glam_args)
                    __D_bucket_16698_prev_16731 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_16698, 0), finch_size(_D_bucket_16698, 1), ))
                    _D_reached_16712 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_16698, 0), finch_size(_D_bucket_16698, 1), ))
                    _changed_16730 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __lo_16710_local_16918 = Finch.Scalar{0.0, Float64}(0.0)
                    __hi_16711_local_16921 = Finch.Scalar{0.0, Float64}(0.0)
                    __changed_16730_local_16924 = Finch.Scalar{false, Bool}(false)
                    (_D_bucket_16698, _bucket_16708, _changed_16730, _delta_16696, _hi_16711, _lo_16710, _start_16697, G, ) = kernel_993f161bfb8849afa4d98b5d8728bb65(_D_bucket_16698, _lo_16710, _hi_16711, G, _bucket_16708, _delta_16696, _start_16697, __D_bucket_16698_prev_16731, _D_reached_16712, _changed_16730, __lo_16710_local_16918, __hi_16711_local_16921, __changed_16730_local_16924, finch_size(_D_bucket_16698, 0), finch_size(_D_bucket_16698, 1))
                    __D_bucket_16698_prev_16731 = glam_release!(__D_bucket_16698_prev_16731, glam_args)
                    __changed_16730_local_16924 = glam_release!(__changed_16730_local_16924, glam_args)
                    __hi_16711_local_16921 = glam_release!(__hi_16711_local_16921, glam_args)
                    __lo_16710_local_16918 = glam_release!(__lo_16710_local_16918, glam_args)
                    _D_reached_16712 = glam_release!(_D_reached_16712, glam_args)
                end
                _changed_16730 = glam_release!(_changed_16730, glam_args)
                D = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_16698, 0), finch_size(_D_bucket_16698, 1), ))
                _remaining_16709 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _condition_16715 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __bucket_16708_local_16953 = Finch.Scalar{0, Int64}(0)
                __start_16697_local_16956 = Finch.Scalar{Inf, Float64}(Inf)
                __delta_16696_local_16959 = Finch.Scalar{0.0, Float64}(0.0)
                __remaining_16709_local_16962 = Finch.Scalar{0, Int64}(0)
                (_bucket_16708, _condition_16715, _delta_16696, _start_16697, D, G, ) = kernel_386c135d04b041c08eaabddb89df653f(_D_bucket_16698, _bucket_16708, _start_16697, _delta_16696, G, D, _remaining_16709, _condition_16715, __bucket_16708_local_16953, __start_16697_local_16956, __delta_16696_local_16959, __remaining_16709_local_16962, finch_size(_D_bucket_16698, 0), finch_size(_D_bucket_16698, 1))
                __bucket_16708_local_16953 = glam_release!(__bucket_16708_local_16953, glam_args)
                __delta_16696_local_16959 = glam_release!(__delta_16696_local_16959, glam_args)
                __remaining_16709_local_16962 = glam_release!(__remaining_16709_local_16962, glam_args)
                __start_16697_local_16956 = glam_release!(__start_16697_local_16956, glam_args)
                _D_bucket_16698 = glam_release!(_D_bucket_16698, glam_args)
                _hi_16711 = glam_release!(_hi_16711, glam_args)
                _lo_16710 = glam_release!(_lo_16710, glam_args)
                _remaining_16709 = glam_release!(_remaining_16709, glam_args)
            end
            _condition_16715 = glam_release!(_condition_16715, glam_args)
            _bucket_16708 = glam_release!(_bucket_16708, glam_args)
            _delta_16696 = glam_release!(_delta_16696, glam_args)
            _start_16697 = glam_release!(_start_16697, glam_args)
        else
            _condition_16727 = glam_release!(_condition_16727, glam_args)
            _G_L_16701 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            _G_H_16704 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            _bucket_16716 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _remaining_16717 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _condition_16726 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            __delta_16696_local_16852 = Finch.Scalar{0.0, Float64}(0.0)
            (_G_H_16704, _G_L_16701, _bucket_16716, _condition_16726, _delta_16696, _start_16697, D, ) = kernel_092a593b2aaf4531b775542088baa7f4(_delta_16696, G, _start_16697, D, _G_L_16701, _G_H_16704, _bucket_16716, _remaining_16717, _condition_16726, __delta_16696_local_16852, finch_size(G, 0), finch_size(G, 1))
            __delta_16696_local_16852 = glam_release!(__delta_16696_local_16852, glam_args)
            _remaining_16717 = glam_release!(_remaining_16717, glam_args)
            while _condition_16726[]
                _condition_16726 = glam_release!(_condition_16726, glam_args)
                _lo_16718 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_16719 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _D_bucket_16698 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                _changed_16734 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_D_bucket_16698, _G_H_16704, _G_L_16701, _bucket_16716, _changed_16734, _delta_16696, _hi_16719, _lo_16718, _start_16697, ) = kernel_83172e3982ed45a0b727829cb69173f0(_start_16697, _bucket_16716, _delta_16696, D, _G_H_16704, _G_L_16701, _lo_16718, _hi_16719, _D_bucket_16698, _changed_16734, finch_size(D, 0), finch_size(D, 1))
                D = glam_release!(D, glam_args)
                while _changed_16734[]
                    _changed_16734 = glam_release!(_changed_16734, glam_args)
                    __D_bucket_16698_prev_16735 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_16698, 0), finch_size(_D_bucket_16698, 1), ))
                    _D_reached_16720 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_16698, 0), finch_size(_D_bucket_16698, 1), ))
                    _changed_16734 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __lo_16718_local_17036 = Finch.Scalar{0.0, Float64}(0.0)
                    __hi_16719_local_17039 = Finch.Scalar{0.0, Float64}(0.0)
                    __changed_16734_local_17042 = Finch.Scalar{false, Bool}(false)
                    (_D_bucket_16698, _G_H_16704, _G_L_16701, _bucket_16716, _changed_16734, _delta_16696, _hi_16719, _lo_16718, _start_16697, ) = kernel_62ab5133aef64a218a7c069ad6446795(_D_bucket_16698, _lo_16718, _hi_16719, _G_L_16701, _G_H_16704, _bucket_16716, _delta_16696, _start_16697, __D_bucket_16698_prev_16735, _D_reached_16720, _changed_16734, __lo_16718_local_17036, __hi_16719_local_17039, __changed_16734_local_17042, finch_size(_D_bucket_16698, 0), finch_size(_D_bucket_16698, 1))
                    __D_bucket_16698_prev_16735 = glam_release!(__D_bucket_16698_prev_16735, glam_args)
                    __changed_16734_local_17042 = glam_release!(__changed_16734_local_17042, glam_args)
                    __hi_16719_local_17039 = glam_release!(__hi_16719_local_17039, glam_args)
                    __lo_16718_local_17036 = glam_release!(__lo_16718_local_17036, glam_args)
                    _D_reached_16720 = glam_release!(_D_reached_16720, glam_args)
                end
                _changed_16734 = glam_release!(_changed_16734, glam_args)
                D = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_16698, 0), finch_size(_D_bucket_16698, 1), ))
                _D_reached_heavy_16723 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_16698, 0), finch_size(_D_bucket_16698, 1), ))
                _remaining_16717 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _condition_16726 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __lo_16718_local_17088 = Finch.Scalar{0.0, Float64}(0.0)
                __hi_16719_local_17091 = Finch.Scalar{0.0, Float64}(0.0)
                __bucket_16716_local_17094 = Finch.Scalar{0, Int64}(0)
                __start_16697_local_17097 = Finch.Scalar{Inf, Float64}(Inf)
                __delta_16696_local_17100 = Finch.Scalar{0.0, Float64}(0.0)
                __remaining_16717_local_17103 = Finch.Scalar{0, Int64}(0)
                (_G_H_16704, _G_L_16701, _bucket_16716, _condition_16726, _delta_16696, _start_16697, D, ) = kernel_85bf660b66c1471ba75fe32340e0ad1a(_D_bucket_16698, _lo_16718, _hi_16719, _G_H_16704, _bucket_16716, _start_16697, _delta_16696, _G_L_16701, D, _D_reached_heavy_16723, _remaining_16717, _condition_16726, __lo_16718_local_17088, __hi_16719_local_17091, __bucket_16716_local_17094, __start_16697_local_17097, __delta_16696_local_17100, __remaining_16717_local_17103, finch_size(_D_bucket_16698, 0), finch_size(_D_bucket_16698, 1))
                __bucket_16716_local_17094 = glam_release!(__bucket_16716_local_17094, glam_args)
                __delta_16696_local_17100 = glam_release!(__delta_16696_local_17100, glam_args)
                __hi_16719_local_17091 = glam_release!(__hi_16719_local_17091, glam_args)
                __lo_16718_local_17088 = glam_release!(__lo_16718_local_17088, glam_args)
                __remaining_16717_local_17103 = glam_release!(__remaining_16717_local_17103, glam_args)
                __start_16697_local_17097 = glam_release!(__start_16697_local_17097, glam_args)
                _D_bucket_16698 = glam_release!(_D_bucket_16698, glam_args)
                _D_reached_heavy_16723 = glam_release!(_D_reached_heavy_16723, glam_args)
                _hi_16719 = glam_release!(_hi_16719, glam_args)
                _lo_16718 = glam_release!(_lo_16718, glam_args)
                _remaining_16717 = glam_release!(_remaining_16717, glam_args)
            end
            _condition_16726 = glam_release!(_condition_16726, glam_args)
            _G_H_16704 = glam_release!(_G_H_16704, glam_args)
            _G_L_16701 = glam_release!(_G_L_16701, glam_args)
            _bucket_16716 = glam_release!(_bucket_16716, glam_args)
            _delta_16696 = glam_release!(_delta_16696, glam_args)
            _start_16697 = glam_release!(_start_16697, glam_args)
        end
    else
        _condition_16729 = glam_release!(_condition_16729, glam_args)
        _changed_16738 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_changed_16738, D, G, ) = kernel_f7f862a32e3a41c7b6819219a36c9acc(D, G, _changed_16738)
        while _changed_16738[]
            _changed_16738 = glam_release!(_changed_16738, glam_args)
            _D_prev_16739 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
            D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
            _changed_16738 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            __changed_16738_local_17133 = Finch.Scalar{false, Bool}(false)
            (_changed_16738, D, G, ) = kernel_79da7758ace74ac8a8e1f459a73490e6(D, G, _D_prev_16739, D_new, _changed_16738, __changed_16738_local_17133, finch_size(D, 0), finch_size(D, 1))
            __changed_16738_local_17133 = glam_release!(__changed_16738_local_17133, glam_args)
            _D_prev_16739 = glam_release!(_D_prev_16739, glam_args)
            D_new = glam_release!(D_new, glam_args)
        end
        _changed_16738 = glam_release!(_changed_16738, glam_args)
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
