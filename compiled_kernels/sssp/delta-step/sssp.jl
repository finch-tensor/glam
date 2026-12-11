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
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), source :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #ok#15627 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#15628 :: FiberTensorFType(ElementLevelFType(fv=False)), ##ok#15627_local#15653 :: FiberTensorFType(ElementLevelFType(fv=True))
# produces: #condition#15628, D, G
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
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#15599 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#15600 :: FiberTensorFType(ElementLevelFType(fv=inf)), #ok#15609 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#15626 :: FiberTensorFType(ElementLevelFType(fv=False)), ##delta#15599_local#15674 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##start#15600_local#15677 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##ok#15609_local#15680 :: FiberTensorFType(ElementLevelFType(fv=True))
# produces: #condition#15626, #delta#15599, #start#15600, D, G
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
# arguments: #delta#15599 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#15600 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#15610 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#15611 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#15616 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #bucket#15610, #condition#15616, #delta#15599, #start#15600, D, G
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
# arguments: #start#15600 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#15610 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#15599 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#15612 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#15613 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#15601 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #changed#15629 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#15601, #bucket#15610, #changed#15629, #delta#15599, #hi#15613, #lo#15612, #start#15600, G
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
    Finch.@finch_kernel function kernel_20212feefb4c407eabfa0559e5195dfa(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v5[] := (v0[] + (v1[] * v2[]))
        v6[] := (v0[] + ((v1[] + 1) * v2[]))
        v7 .= Inf
        for v13 = 1:v9
            v7[v13] <<Finch.initwrite(Inf)>>= v3[v13]
        end
        v8[] := true
        return v7,v1,v8,v2,v6,v5,v0,v4
    end
end)

# block kernel 4
# arguments: #D_bucket#15601 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#15612 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#15613 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#15610 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#15599 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#15600 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##D_bucket#15601_prev#15630 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#15614 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #changed#15629 :: FiberTensorFType(ElementLevelFType(fv=False)), ##lo#15612_local#15794 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##hi#15613_local#15797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##changed#15629_local#15800 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#15601, #bucket#15610, #changed#15629, #delta#15599, #hi#15613, #lo#15612, #start#15600, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v9 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{false, Bool}(false)
        v13 = 1
    Finch.@finch_kernel function kernel_b742460d58e74a02a3e3fb84e900a8fd(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v10 .= 0.0
        v10[] := v1[]
        v11 .= 0.0
        v11[] := v2[]
        v7 .= Inf
        v8 .= Inf
        for v18 = 1:v13
            let v19 = v0[v18]
                v7[v18] <<Finch.initwrite(Inf)>>= v19
                if !isequal(v19,Inf)
                    for v20 = 1:v13
                        let v21 = v3[v20,v18]
                            if !isequal((ifelse(Finch.logical_and((v19 >= v10[]),(v19 < v11[])),v19,Inf) + v21),Inf)
                                v8[v20] <<min>>= (ifelse(Finch.logical_and((v19 >= v10[]),(v19 < v11[])),v19,Inf) + v21)
                            end
                        end
                    end
                end
            end
        end
        for v22 = 1:v13
            v0[v22] <<min>>= v8[v22]
        end
        v12 .= false
        for v23 = 1:v13
            v12[] <<Finch.logical_or>>= !isequal(v0[v23],v7[v23])
        end
        v9 .= false
        v9[] := v12[]
        return v0,v4,v9,v5,v2,v1,v6,v3
    end
end)

# block kernel 5
# arguments: #D_bucket#15601 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#15610 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#15600 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#15599 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #remaining#15611 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#15616 :: FiberTensorFType(ElementLevelFType(fv=False)), ##bucket#15610_local#15825 :: FiberTensorFType(ElementLevelFType(fv=0)), ##start#15600_local#15828 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##delta#15599_local#15831 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##remaining#15611_local#15834 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #bucket#15610, #condition#15616, #delta#15599, #start#15600, D, G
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

# block kernel 6
# arguments: #delta#15599 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #start#15600 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#15603 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#15606 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#15617 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#15618 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#15625 :: FiberTensorFType(ElementLevelFType(fv=False)), ##delta#15599_local#15738 :: FiberTensorFType(ElementLevelFType(fv=0.0))
# produces: #G_H#15606, #G_L#15603, #bucket#15617, #condition#15625, #delta#15599, #start#15600, D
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

# block kernel 7
# arguments: #start#15600 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#15617 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#15599 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#15606 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#15603 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#15619 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#15620 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#15601 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #changed#15632 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#15601, #G_H#15606, #G_L#15603, #bucket#15617, #changed#15632, #delta#15599, #hi#15620, #lo#15619, #start#15600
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
    Finch.@finch_kernel function kernel_05e642ccd272445da6abdfec3d5f168d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v6[] := (v0[] + (v1[] * v2[]))
        v7[] := (v0[] + ((v1[] + 1) * v2[]))
        v8 .= Inf
        for v16 = 1:v10
            v8[v16] <<Finch.initwrite(Inf)>>= v3[v16]
        end
        v9[] := true
        return v8,v4,v5,v1,v9,v2,v7,v6,v0
    end
end)

# block kernel 8
# arguments: #D_bucket#15601 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#15619 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#15620 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#15603 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#15606 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#15617 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#15599 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#15600 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##D_bucket#15601_prev#15633 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#15621 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #changed#15632 :: FiberTensorFType(ElementLevelFType(fv=False)), ##lo#15619_local#15898 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##hi#15620_local#15901 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##changed#15632_local#15904 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#15601, #G_H#15606, #G_L#15603, #bucket#15617, #changed#15632, #delta#15599, #hi#15620, #lo#15619, #start#15600
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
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
    Finch.@finch_kernel function kernel_79dbaaef272d4fdbbafa6d7f23eba846(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v11 .= 0.0
        v11[] := v1[]
        v12 .= 0.0
        v12[] := v2[]
        v8 .= Inf
        v9 .= Inf
        for v21 = 1:v14
            let v22 = v0[v21]
                v8[v21] <<Finch.initwrite(Inf)>>= v22
                if !isequal(v22,Inf)
                    for v23 = 1:v14
                        let v24 = v3[v23,v21]
                            if !isequal((ifelse(Finch.logical_and((v22 >= v11[]),(v22 < v12[])),v22,Inf) + v24),Inf)
                                v9[v23] <<min>>= (ifelse(Finch.logical_and((v22 >= v11[]),(v22 < v12[])),v22,Inf) + v24)
                            end
                        end
                    end
                end
            end
        end
        for v25 = 1:v14
            v0[v25] <<min>>= v9[v25]
        end
        v13 .= false
        for v26 = 1:v14
            v13[] <<Finch.logical_or>>= !isequal(v0[v26],v8[v26])
        end
        v10 .= false
        v10[] := v13[]
        return v0,v4,v3,v5,v10,v6,v2,v1,v7
    end
end)

# block kernel 9
# arguments: #D_bucket#15601 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#15619 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#15620 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#15606 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#15617 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#15600 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#15599 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#15603 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached_heavy#15623 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #remaining#15618 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#15625 :: FiberTensorFType(ElementLevelFType(fv=False)), ##lo#15619_local#15943 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##hi#15620_local#15946 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##bucket#15617_local#15949 :: FiberTensorFType(ElementLevelFType(fv=0)), ##start#15600_local#15952 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##delta#15599_local#15955 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##remaining#15618_local#15958 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #G_H#15606, #G_L#15603, #bucket#15617, #condition#15625, #delta#15599, #start#15600, D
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

# block kernel 10
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#15635 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #changed#15635, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
    Finch.@finch_kernel function kernel_c141d41f6b964598ae85503e60d55886(v0,v1,v2)
        v2[] := true
        return v2,v0,v1
    end
end)

# block kernel 11
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#15636 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #changed#15635 :: FiberTensorFType(ElementLevelFType(fv=False)), ##changed#15635_local#15981 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #changed#15635, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = 1
    Finch.@finch_kernel function kernel_daf5518bae0e40888ef0544d44567dd2(v0,v1,v2,v3,v4,v5,v6)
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
            v5[] <<Finch.logical_or>>= !isequal(v0[v15],v2[v15])
        end
        v4 .= false
        v4[] := v5[]
        return v4,v0,v1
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
glam_alloc_8(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(Inf, glam_buffer(fill(Float64(Inf), 0))), d2, glam_index_buffer(zeros(Int64, d1 + 1)), glam_index_buffer(Int64[])), d1))
const GLAM_POOL_8 = glam_pool(typeof(glam_alloc_8(1, 1)))

function sssp(G, source)
    local nG0, D, _ok_15627, _condition_15628, __ok_15627_local_15653, _delta_15599, _start_15600, _ok_15609, _condition_15626, __delta_15599_local_15674, __start_15600_local_15677, __ok_15609_local_15680, _bucket_15610, _remaining_15611, _condition_15616, _lo_15612, _hi_15613, _D_bucket_15601, _changed_15629, __D_bucket_15601_prev_15630, _D_reached_15614, __lo_15612_local_15794, __hi_15613_local_15797, __changed_15629_local_15800, __bucket_15610_local_15825, __start_15600_local_15828, __delta_15599_local_15831, __remaining_15611_local_15834, _G_L_15603, _G_H_15606, _bucket_15617, _remaining_15618, _condition_15625, __delta_15599_local_15738, _lo_15619, _hi_15620, _changed_15632, __D_bucket_15601_prev_15633, _D_reached_15621, __lo_15619_local_15898, __hi_15620_local_15901, __changed_15632_local_15904, _D_reached_heavy_15623, __lo_15619_local_15943, __hi_15620_local_15946, __bucket_15617_local_15949, __start_15600_local_15952, __delta_15599_local_15955, __remaining_15618_local_15958, _changed_15635, _D_prev_15636, D_new, __changed_15635_local_15981
    glam_args = (G, source, )
    nG0 = glam_size(G, 0)
    D = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, glam_buffer(fill(Float64(Inf), Int(nG0[])))), Int(nG0[])))
    nG0 = glam_release!(nG0, glam_args)
    _ok_15627 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _condition_15628 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    __ok_15627_local_15653 = Finch.Scalar{true, Bool}(true)
    (_condition_15628, D, G, ) = kernel_1cc15de2d8e94ea98790c292a6adcbb0(D, source, G, _ok_15627, _condition_15628, __ok_15627_local_15653, finch_size(G, 0), finch_size(G, 1))
    __ok_15627_local_15653 = glam_release!(__ok_15627_local_15653, glam_args)
    _ok_15627 = glam_release!(_ok_15627, glam_args)
    if _condition_15628[]
        _condition_15628 = glam_release!(_condition_15628, glam_args)
        _delta_15599 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        _start_15600 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _ok_15609 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        _condition_15626 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        __delta_15599_local_15674 = Finch.Scalar{0.0, Float64}(0.0)
        __start_15600_local_15677 = Finch.Scalar{Inf, Float64}(Inf)
        __ok_15609_local_15680 = Finch.Scalar{true, Bool}(true)
        (_condition_15626, _delta_15599, _start_15600, D, G, ) = kernel_bb7a03aee1fd410d9ceb50a625999051(D, G, _delta_15599, _start_15600, _ok_15609, _condition_15626, __delta_15599_local_15674, __start_15600_local_15677, __ok_15609_local_15680, finch_size(D, 0), finch_size(G, 0), finch_size(G, 1))
        __delta_15599_local_15674 = glam_release!(__delta_15599_local_15674, glam_args)
        __ok_15609_local_15680 = glam_release!(__ok_15609_local_15680, glam_args)
        __start_15600_local_15677 = glam_release!(__start_15600_local_15677, glam_args)
        _ok_15609 = glam_release!(_ok_15609, glam_args)
        if _condition_15626[]
            _condition_15626 = glam_release!(_condition_15626, glam_args)
            _bucket_15610 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _remaining_15611 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _condition_15616 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (_bucket_15610, _condition_15616, _delta_15599, _start_15600, D, G, ) = kernel_36478c8e7b9242fa8a6e45a462e3c0ee(_delta_15599, _start_15600, D, G, _bucket_15610, _remaining_15611, _condition_15616)
            _remaining_15611 = glam_release!(_remaining_15611, glam_args)
            while _condition_15616[]
                _condition_15616 = glam_release!(_condition_15616, glam_args)
                _lo_15612 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _hi_15613 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _D_bucket_15601 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                _changed_15629 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (_D_bucket_15601, _bucket_15610, _changed_15629, _delta_15599, _hi_15613, _lo_15612, _start_15600, G, ) = kernel_20212feefb4c407eabfa0559e5195dfa(_start_15600, _bucket_15610, _delta_15599, D, G, _lo_15612, _hi_15613, _D_bucket_15601, _changed_15629, finch_size(D, 0))
                D = glam_release!(D, glam_args)
                while _changed_15629[]
                    _changed_15629 = glam_release!(_changed_15629, glam_args)
                    __D_bucket_15601_prev_15630 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_15601, 0), ))
                    _D_reached_15614 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_15601, 0), ))
                    _changed_15629 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __lo_15612_local_15794 = Finch.Scalar{0.0, Float64}(0.0)
                    __hi_15613_local_15797 = Finch.Scalar{0.0, Float64}(0.0)
                    __changed_15629_local_15800 = Finch.Scalar{false, Bool}(false)
                    (_D_bucket_15601, _bucket_15610, _changed_15629, _delta_15599, _hi_15613, _lo_15612, _start_15600, G, ) = kernel_b742460d58e74a02a3e3fb84e900a8fd(_D_bucket_15601, _lo_15612, _hi_15613, G, _bucket_15610, _delta_15599, _start_15600, __D_bucket_15601_prev_15630, _D_reached_15614, _changed_15629, __lo_15612_local_15794, __hi_15613_local_15797, __changed_15629_local_15800, finch_size(_D_bucket_15601, 0))
                    __D_bucket_15601_prev_15630 = glam_release!(__D_bucket_15601_prev_15630, glam_args)
                    __changed_15629_local_15800 = glam_release!(__changed_15629_local_15800, glam_args)
                    __hi_15613_local_15797 = glam_release!(__hi_15613_local_15797, glam_args)
                    __lo_15612_local_15794 = glam_release!(__lo_15612_local_15794, glam_args)
                    _D_reached_15614 = glam_release!(_D_reached_15614, glam_args)
                end
                _changed_15629 = glam_release!(_changed_15629, glam_args)
                D = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_15601, 0), ))
                _remaining_15611 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                _condition_15616 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                __bucket_15610_local_15825 = Finch.Scalar{0, Int64}(0)
                __start_15600_local_15828 = Finch.Scalar{Inf, Float64}(Inf)
                __delta_15599_local_15831 = Finch.Scalar{0.0, Float64}(0.0)
                __remaining_15611_local_15834 = Finch.Scalar{0, Int64}(0)
                (_bucket_15610, _condition_15616, _delta_15599, _start_15600, D, G, ) = kernel_fdb13e1144c04ab28704bd7730346e3f(_D_bucket_15601, _bucket_15610, _start_15600, _delta_15599, G, D, _remaining_15611, _condition_15616, __bucket_15610_local_15825, __start_15600_local_15828, __delta_15599_local_15831, __remaining_15611_local_15834, finch_size(_D_bucket_15601, 0))
                __bucket_15610_local_15825 = glam_release!(__bucket_15610_local_15825, glam_args)
                __delta_15599_local_15831 = glam_release!(__delta_15599_local_15831, glam_args)
                __remaining_15611_local_15834 = glam_release!(__remaining_15611_local_15834, glam_args)
                __start_15600_local_15828 = glam_release!(__start_15600_local_15828, glam_args)
                _D_bucket_15601 = glam_release!(_D_bucket_15601, glam_args)
                _hi_15613 = glam_release!(_hi_15613, glam_args)
                _lo_15612 = glam_release!(_lo_15612, glam_args)
                _remaining_15611 = glam_release!(_remaining_15611, glam_args)
            end
            _condition_15616 = glam_release!(_condition_15616, glam_args)
            _bucket_15610 = glam_release!(_bucket_15610, glam_args)
            _delta_15599 = glam_release!(_delta_15599, glam_args)
            _start_15600 = glam_release!(_start_15600, glam_args)
        else
            _condition_15626 = glam_release!(_condition_15626, glam_args)
            _G_L_15603 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            _G_H_15606 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            _bucket_15617 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _remaining_15618 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _condition_15625 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            __delta_15599_local_15738 = Finch.Scalar{0.0, Float64}(0.0)
            (_G_H_15606, _G_L_15603, _bucket_15617, _condition_15625, _delta_15599, _start_15600, D, ) = kernel_b8046439d7404d43b25c43c9f5fd1df9(_delta_15599, G, _start_15600, D, _G_L_15603, _G_H_15606, _bucket_15617, _remaining_15618, _condition_15625, __delta_15599_local_15738, finch_size(G, 0), finch_size(G, 1))
            __delta_15599_local_15738 = glam_release!(__delta_15599_local_15738, glam_args)
            _remaining_15618 = glam_release!(_remaining_15618, glam_args)
            while _condition_15625[]
                _condition_15625 = glam_release!(_condition_15625, glam_args)
                _lo_15619 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _hi_15620 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _D_bucket_15601 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                _changed_15632 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (_D_bucket_15601, _G_H_15606, _G_L_15603, _bucket_15617, _changed_15632, _delta_15599, _hi_15620, _lo_15619, _start_15600, ) = kernel_05e642ccd272445da6abdfec3d5f168d(_start_15600, _bucket_15617, _delta_15599, D, _G_H_15606, _G_L_15603, _lo_15619, _hi_15620, _D_bucket_15601, _changed_15632, finch_size(D, 0))
                D = glam_release!(D, glam_args)
                while _changed_15632[]
                    _changed_15632 = glam_release!(_changed_15632, glam_args)
                    __D_bucket_15601_prev_15633 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_15601, 0), ))
                    _D_reached_15621 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_15601, 0), ))
                    _changed_15632 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __lo_15619_local_15898 = Finch.Scalar{0.0, Float64}(0.0)
                    __hi_15620_local_15901 = Finch.Scalar{0.0, Float64}(0.0)
                    __changed_15632_local_15904 = Finch.Scalar{false, Bool}(false)
                    (_D_bucket_15601, _G_H_15606, _G_L_15603, _bucket_15617, _changed_15632, _delta_15599, _hi_15620, _lo_15619, _start_15600, ) = kernel_79dbaaef272d4fdbbafa6d7f23eba846(_D_bucket_15601, _lo_15619, _hi_15620, _G_L_15603, _G_H_15606, _bucket_15617, _delta_15599, _start_15600, __D_bucket_15601_prev_15633, _D_reached_15621, _changed_15632, __lo_15619_local_15898, __hi_15620_local_15901, __changed_15632_local_15904, finch_size(_D_bucket_15601, 0))
                    __D_bucket_15601_prev_15633 = glam_release!(__D_bucket_15601_prev_15633, glam_args)
                    __changed_15632_local_15904 = glam_release!(__changed_15632_local_15904, glam_args)
                    __hi_15620_local_15901 = glam_release!(__hi_15620_local_15901, glam_args)
                    __lo_15619_local_15898 = glam_release!(__lo_15619_local_15898, glam_args)
                    _D_reached_15621 = glam_release!(_D_reached_15621, glam_args)
                end
                _changed_15632 = glam_release!(_changed_15632, glam_args)
                D = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_15601, 0), ))
                _D_reached_heavy_15623 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_15601, 0), ))
                _remaining_15618 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                _condition_15625 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                __lo_15619_local_15943 = Finch.Scalar{0.0, Float64}(0.0)
                __hi_15620_local_15946 = Finch.Scalar{0.0, Float64}(0.0)
                __bucket_15617_local_15949 = Finch.Scalar{0, Int64}(0)
                __start_15600_local_15952 = Finch.Scalar{Inf, Float64}(Inf)
                __delta_15599_local_15955 = Finch.Scalar{0.0, Float64}(0.0)
                __remaining_15618_local_15958 = Finch.Scalar{0, Int64}(0)
                (_G_H_15606, _G_L_15603, _bucket_15617, _condition_15625, _delta_15599, _start_15600, D, ) = kernel_9006dc88619143b28db5d67323582ed9(_D_bucket_15601, _lo_15619, _hi_15620, _G_H_15606, _bucket_15617, _start_15600, _delta_15599, _G_L_15603, D, _D_reached_heavy_15623, _remaining_15618, _condition_15625, __lo_15619_local_15943, __hi_15620_local_15946, __bucket_15617_local_15949, __start_15600_local_15952, __delta_15599_local_15955, __remaining_15618_local_15958, finch_size(_D_bucket_15601, 0))
                __bucket_15617_local_15949 = glam_release!(__bucket_15617_local_15949, glam_args)
                __delta_15599_local_15955 = glam_release!(__delta_15599_local_15955, glam_args)
                __hi_15620_local_15946 = glam_release!(__hi_15620_local_15946, glam_args)
                __lo_15619_local_15943 = glam_release!(__lo_15619_local_15943, glam_args)
                __remaining_15618_local_15958 = glam_release!(__remaining_15618_local_15958, glam_args)
                __start_15600_local_15952 = glam_release!(__start_15600_local_15952, glam_args)
                _D_bucket_15601 = glam_release!(_D_bucket_15601, glam_args)
                _D_reached_heavy_15623 = glam_release!(_D_reached_heavy_15623, glam_args)
                _hi_15620 = glam_release!(_hi_15620, glam_args)
                _lo_15619 = glam_release!(_lo_15619, glam_args)
                _remaining_15618 = glam_release!(_remaining_15618, glam_args)
            end
            _condition_15625 = glam_release!(_condition_15625, glam_args)
            _G_H_15606 = glam_release!(_G_H_15606, glam_args)
            _G_L_15603 = glam_release!(_G_L_15603, glam_args)
            _bucket_15617 = glam_release!(_bucket_15617, glam_args)
            _delta_15599 = glam_release!(_delta_15599, glam_args)
            _start_15600 = glam_release!(_start_15600, glam_args)
        end
    else
        _condition_15628 = glam_release!(_condition_15628, glam_args)
        _changed_15635 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (_changed_15635, D, G, ) = kernel_c141d41f6b964598ae85503e60d55886(D, G, _changed_15635)
        while _changed_15635[]
            _changed_15635 = glam_release!(_changed_15635, glam_args)
            _D_prev_15636 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
            D_new = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
            _changed_15635 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            __changed_15635_local_15981 = Finch.Scalar{false, Bool}(false)
            (_changed_15635, D, G, ) = kernel_daf5518bae0e40888ef0544d44567dd2(D, G, _D_prev_15636, D_new, _changed_15635, __changed_15635_local_15981, finch_size(D, 0))
            __changed_15635_local_15981 = glam_release!(__changed_15635_local_15981, glam_args)
            _D_prev_15636 = glam_release!(_D_prev_15636, glam_args)
            D_new = glam_release!(D_new, glam_args)
        end
        _changed_15635 = glam_release!(_changed_15635, glam_args)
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
