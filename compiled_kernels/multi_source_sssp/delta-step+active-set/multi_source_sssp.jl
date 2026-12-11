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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #ok#17179 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#17180 :: FiberTensorFType(ElementLevelFType(fv=False)), ##ok#17179_local#17231 :: FiberTensorFType(ElementLevelFType(fv=True))
# produces: #condition#17180, D, G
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
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#17147 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17148 :: FiberTensorFType(ElementLevelFType(fv=inf)), #ok#17158 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#17178 :: FiberTensorFType(ElementLevelFType(fv=False)), ##delta#17147_local#17254 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##start#17148_local#17257 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##ok#17158_local#17260 :: FiberTensorFType(ElementLevelFType(fv=True))
# produces: #condition#17178, #delta#17147, #start#17148, D, G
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
# arguments: #delta#17147 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17148 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#17159 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#17160 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#17166 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #bucket#17159, #condition#17166, #delta#17147, #start#17148, D, G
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
# arguments: #start#17148 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#17159 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17147 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#17161 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#17162 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#17149 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #changed#17181 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#17149, #bucket#17159, #changed#17181, #delta#17147, #hi#17162, #lo#17161, #start#17148, D, G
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
    Finch.@finch_kernel function kernel_e153b4b454dd4de7942b8b748a4d089c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v5[] := (v0[] + (v1[] * v2[]))
        v6[] := (v0[] + ((v1[] + 1) * v2[]))
        v7 .= Inf
        for v15 = 1:v9
            for v16 = 1:v10
                v7[v16,v15] <<Finch.initwrite(Inf)>>= v3[v16,v15]
            end
        end
        v8[] := true
        return v7,v1,v8,v2,v6,v5,v0,v3,v4
    end
end)

# block kernel 4
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#17161 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#17162 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#17149 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#17159 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17147 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17148 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##D_bucket#17149_prev#17193 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#17163 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #changed#17181 :: FiberTensorFType(ElementLevelFType(fv=False)), ##lo#17161_local#17391 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##hi#17162_local#17394 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##changed#17181_local#17397 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#17149_prev#17193, #D_bucket#17149, #D_reached#17163, #bucket#17159, #changed#17181, #delta#17147, #hi#17162, #lo#17161, #start#17148, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1), 1))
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
    Finch.@finch_kernel function kernel_8ca677f0f8fc44aea25bddf5ef22da5f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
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
                v4[v30,v29] <<min>>= v9[v30,v29]
            end
        end
        v13 .= false
        for v31 = 1:v14
            for v32 = 1:v15
                v13[] <<Finch.logical_or>>= ifelse(!isequal(v9[v32,v31],Inf),!isequal(v4[v32,v31],v0[v32,v31]),false)
            end
        end
        v10 .= false
        v10[] := v13[]
        return v8,v4,v9,v5,v10,v6,v2,v1,v7,v3
    end
end)

# block kernel 5
# arguments: #D_reached#17163 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#17149_prev#17193 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#17149 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#17161 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#17162 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#17159 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17147 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17148 :: FiberTensorFType(ElementLevelFType(fv=inf)), #active#17194 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #changed#17181 :: FiberTensorFType(ElementLevelFType(fv=False)), ##lo#17161_local#17481 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##hi#17162_local#17484 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##changed#17181_local#17487 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#17149_prev#17193, #D_bucket#17149, #D_reached#17163, #bucket#17159, #changed#17181, #delta#17147, #hi#17162, #lo#17161, #start#17148, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{false, Bool}(false)
        v14 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_bf0fda0c74c44e69bb597f217def3aac(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v11 .= 0.0
        v11[] := v3[]
        v12 .= 0.0
        v12[] := v4[]
        v9 .= false
        for v24 = 1:v14
            for v25 = 1:v15
                let v26 = v2[v25,v24]
                    let v27 = v1[v25,v24]
                        let v28 = v0[v25,v24]
                            if !isequal(ifelse(!isequal(v28,Inf),!isequal(v27,v26),false),false)
                                v9[v25,v24] <<Finch.initwrite(false)>>= ifelse(!isequal(v28,Inf),!isequal(v27,v26),false)
                            end
                        end
                    end
                end
            end
        end
        v0 .= Inf
        for v29 = 1:v14
            for v30 = 1:v15
                let v31 = v2[v30,v29]
                    let v32 = v9[v30,v29]
                        if v32
                            v1[v30,v29] := v31
                        end
                        if !isequal(v32,false)
                            if !isequal(v31,Inf)
                                for v33 = 1:v15
                                    let v34 = v5[v33,v30]
                                        if !isequal((ifelse(v32,0,Inf) + ifelse(Finch.logical_and((v31 >= v11[]),(v31 < v12[])),v31,Inf) + v34),Inf)
                                            v0[v33,v29] <<min>>= (ifelse(v32,0,Inf) + ifelse(Finch.logical_and((v31 >= v11[]),(v31 < v12[])),v31,Inf) + v34)
                                        end
                                    end
                                end
                            end
                        end
                    end
                end
            end
        end
        for v35 = 1:v14
            for v36 = 1:v15
                v2[v36,v35] <<min>>= v0[v36,v35]
            end
        end
        v13 .= false
        for v37 = 1:v14
            for v38 = 1:v15
                v13[] <<Finch.logical_or>>= ifelse(!isequal(v0[v38,v37],Inf),!isequal(v2[v38,v37],v1[v38,v37]),false)
            end
        end
        v10 .= false
        v10[] := v13[]
        return v1,v2,v0,v6,v10,v7,v4,v3,v8,v5
    end
end)

# block kernel 6
# arguments: #D_bucket#17149 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#17159 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#17148 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#17147 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #remaining#17160 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#17166 :: FiberTensorFType(ElementLevelFType(fv=False)), ##bucket#17159_local#17426 :: FiberTensorFType(ElementLevelFType(fv=0)), ##start#17148_local#17429 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##delta#17147_local#17432 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##remaining#17160_local#17435 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #bucket#17159, #condition#17166, #delta#17147, #start#17148, D, G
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

# block kernel 7
# arguments: #delta#17147 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #start#17148 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#17152 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#17155 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#17167 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#17168 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#17177 :: FiberTensorFType(ElementLevelFType(fv=False)), ##delta#17147_local#17321 :: FiberTensorFType(ElementLevelFType(fv=0.0))
# produces: #G_H#17155, #G_L#17152, #bucket#17167, #condition#17177, #delta#17147, #start#17148, D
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

# block kernel 8
# arguments: #start#17148 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#17167 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17147 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#17155 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#17152 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#17169 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#17170 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#17149 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #changed#17185 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#17149, #G_H#17155, #G_L#17152, #bucket#17167, #changed#17185, #delta#17147, #hi#17170, #lo#17169, #start#17148, D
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
    Finch.@finch_kernel function kernel_721b183dcd934db3ba827460b74f8d35(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v6[] := (v0[] + (v1[] * v2[]))
        v7[] := (v0[] + ((v1[] + 1) * v2[]))
        v8 .= Inf
        for v18 = 1:v10
            for v19 = 1:v11
                v8[v19,v18] <<Finch.initwrite(Inf)>>= v3[v19,v18]
            end
        end
        v9[] := true
        return v8,v4,v5,v1,v9,v2,v7,v6,v0,v3
    end
end)

# block kernel 9
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#17169 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#17170 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#17152 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#17149 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#17155 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#17167 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17147 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17148 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##D_bucket#17149_prev#17195 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#17171 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #changed#17185 :: FiberTensorFType(ElementLevelFType(fv=False)), ##lo#17169_local#17565 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##hi#17170_local#17568 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##changed#17185_local#17571 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#17149_prev#17195, #D_bucket#17149, #D_reached#17171, #G_H#17155, #G_L#17152, #bucket#17167, #changed#17185, #delta#17147, #hi#17170, #lo#17169, #start#17148
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{false, Bool}(false)
        v15 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_c59d578f0f8d4f0c800870b5a18ce577(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v12 .= 0.0
        v12[] := v1[]
        v13 .= 0.0
        v13[] := v2[]
        v9 .= Inf
        v10 .= Inf
        for v27 = 1:v15
            for v28 = 1:v16
                let v29 = v0[v28,v27]
                    v9[v28,v27] <<Finch.initwrite(Inf)>>= v29
                    if !isequal(v29,Inf)
                        for v30 = 1:v16
                            let v31 = v3[v30,v28]
                                if !isequal((ifelse(Finch.logical_and((v29 >= v12[]),(v29 < v13[])),v29,Inf) + v31),Inf)
                                    v10[v30,v27] <<min>>= (ifelse(Finch.logical_and((v29 >= v12[]),(v29 < v13[])),v29,Inf) + v31)
                                end
                            end
                        end
                    end
                end
            end
        end
        for v32 = 1:v15
            for v33 = 1:v16
                v4[v33,v32] <<min>>= v10[v33,v32]
            end
        end
        v14 .= false
        for v34 = 1:v15
            for v35 = 1:v16
                v14[] <<Finch.logical_or>>= ifelse(!isequal(v10[v35,v34],Inf),!isequal(v4[v35,v34],v0[v35,v34]),false)
            end
        end
        v11 .= false
        v11[] := v14[]
        return v9,v4,v10,v5,v3,v6,v11,v7,v2,v1,v8
    end
end)

# block kernel 10
# arguments: #D_reached#17171 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#17149_prev#17195 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#17149 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#17169 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#17170 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#17152 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#17155 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#17167 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17147 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17148 :: FiberTensorFType(ElementLevelFType(fv=inf)), #active#17196 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #changed#17185 :: FiberTensorFType(ElementLevelFType(fv=False)), ##lo#17169_local#17682 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##hi#17170_local#17685 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##changed#17185_local#17688 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#17149_prev#17195, #D_bucket#17149, #D_reached#17171, #G_H#17155, #G_L#17152, #bucket#17167, #changed#17185, #delta#17147, #hi#17170, #lo#17169, #start#17148
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{false, Bool}(false)
        v15 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_75d0524bef17457fac08f70e8af3af5b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v12 .= 0.0
        v12[] := v3[]
        v13 .= 0.0
        v13[] := v4[]
        v10 .= false
        for v27 = 1:v15
            for v28 = 1:v16
                let v29 = v2[v28,v27]
                    let v30 = v1[v28,v27]
                        let v31 = v0[v28,v27]
                            if !isequal(ifelse(!isequal(v31,Inf),!isequal(v30,v29),false),false)
                                v10[v28,v27] <<Finch.initwrite(false)>>= ifelse(!isequal(v31,Inf),!isequal(v30,v29),false)
                            end
                        end
                    end
                end
            end
        end
        v0 .= Inf
        for v32 = 1:v15
            for v33 = 1:v16
                let v34 = v2[v33,v32]
                    let v35 = v10[v33,v32]
                        if v35
                            v1[v33,v32] := v34
                        end
                        if !isequal(v35,false)
                            if !isequal(v34,Inf)
                                for v36 = 1:v16
                                    let v37 = v5[v36,v33]
                                        if !isequal((ifelse(v35,0,Inf) + ifelse(Finch.logical_and((v34 >= v12[]),(v34 < v13[])),v34,Inf) + v37),Inf)
                                            v0[v36,v32] <<min>>= (ifelse(v35,0,Inf) + ifelse(Finch.logical_and((v34 >= v12[]),(v34 < v13[])),v34,Inf) + v37)
                                        end
                                    end
                                end
                            end
                        end
                    end
                end
            end
        end
        for v38 = 1:v15
            for v39 = 1:v16
                v2[v39,v38] <<min>>= v0[v39,v38]
            end
        end
        v14 .= false
        for v40 = 1:v15
            for v41 = 1:v16
                v14[] <<Finch.logical_or>>= ifelse(!isequal(v0[v41,v40],Inf),!isequal(v2[v41,v40],v1[v41,v40]),false)
            end
        end
        v11 .= false
        v11[] := v14[]
        return v1,v2,v0,v6,v5,v7,v11,v8,v4,v3,v9
    end
end)

# block kernel 11
# arguments: #D_bucket#17149 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#17169 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#17170 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#17155 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#17167 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#17148 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#17147 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#17152 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#17174 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #remaining#17168 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#17177 :: FiberTensorFType(ElementLevelFType(fv=False)), ##lo#17169_local#17617 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##hi#17170_local#17620 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##bucket#17167_local#17623 :: FiberTensorFType(ElementLevelFType(fv=0)), ##start#17148_local#17626 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##delta#17147_local#17629 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##remaining#17168_local#17632 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #G_H#17155, #G_L#17152, #bucket#17167, #condition#17177, #delta#17147, #start#17148, D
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

# block kernel 12
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#17189 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #changed#17189, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
    Finch.@finch_kernel function kernel_f7f862a32e3a41c7b6819219a36c9acc(v0,v1,v2)
        v2[] := true
        return v2,v0,v1
    end
end)

# block kernel 13
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17197 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #changed#17189 :: FiberTensorFType(ElementLevelFType(fv=False)), ##changed#17189_local#17718 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_prev#17197, #changed#17189, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = 1
        v7 = 1
    Finch.@finch_kernel function kernel_6fd3fc027f944465a9b19846332c124c(v0,v1,v2,v3,v4,v5,v6,v7)
        v2 .= Inf
        v3 .= Inf
        for v14 = 1:v6
            for v15 = 1:v7
                let v16 = v0[v15,v14]
                    v2[v15,v14] <<Finch.initwrite(Inf)>>= v16
                    if !isequal(v16,Inf)
                        for v17 = 1:v7
                            let v18 = v1[v17,v15]
                                if !isequal((v16 + v18),Inf)
                                    v3[v17,v14] <<min>>= (v16 + v18)
                                end
                            end
                        end
                    end
                end
            end
        end
        for v19 = 1:v6
            for v20 = 1:v7
                v0[v20,v19] <<min>>= v3[v20,v19]
            end
        end
        v5 .= false
        for v21 = 1:v6
            for v22 = 1:v7
                v5[] <<Finch.logical_or>>= ifelse(!isequal(v3[v22,v21],Inf),!isequal(v0[v22,v21],v2[v22,v21]),false)
            end
        end
        v4 .= false
        v4[] := v5[]
        return v2,v4,v0,v3,v1
    end
end)

# block kernel 14
# arguments: D_new :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17197 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#17198 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #changed#17189 :: FiberTensorFType(ElementLevelFType(fv=False)), ##changed#17189_local#17754 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_prev#17197, #changed#17189, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(Inf, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = 1
        v8 = 1
    Finch.@finch_kernel function kernel_4085a1cfaa9e4d07bec46e463c168868(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v4 .= false
        for v17 = 1:v7
            for v18 = 1:v8
                let v19 = v2[v18,v17]
                    let v20 = v1[v18,v17]
                        let v21 = v0[v18,v17]
                            if !isequal(ifelse(!isequal(v21,Inf),!isequal(v20,v19),false),false)
                                v4[v18,v17] <<Finch.initwrite(false)>>= ifelse(!isequal(v21,Inf),!isequal(v20,v19),false)
                            end
                        end
                    end
                end
            end
        end
        v0 .= Inf
        for v22 = 1:v7
            for v23 = 1:v8
                let v24 = v2[v23,v22]
                    let v25 = v4[v23,v22]
                        if v25
                            v1[v23,v22] := v24
                        end
                        if !isequal(v25,false)
                            if !isequal(v24,Inf)
                                for v26 = 1:v8
                                    let v27 = v3[v26,v23]
                                        if !isequal((ifelse(v25,0,Inf) + v24 + v27),Inf)
                                            v0[v26,v22] <<min>>= (ifelse(v25,0,Inf) + v24 + v27)
                                        end
                                    end
                                end
                            end
                        end
                    end
                end
            end
        end
        for v28 = 1:v7
            for v29 = 1:v8
                v2[v29,v28] <<min>>= v0[v29,v28]
            end
        end
        v6 .= false
        for v30 = 1:v7
            for v31 = 1:v8
                v6[] <<Finch.logical_or>>= ifelse(!isequal(v0[v31,v30],Inf),!isequal(v2[v31,v30],v1[v31,v30]),false)
            end
        end
        v5 .= false
        v5[] := v6[]
        return v1,v5,v2,v0,v3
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
glam_alloc_8(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, glam_buffer(fill(Bool(false), d1 * d2))), d2, glam_index_buffer(zeros(Int64, d1 + 1)), glam_buffer(zeros(Bool, d1 * d2)), glam_index_buffer(Int64[])), d1))
const GLAM_POOL_8 = glam_pool(typeof(glam_alloc_8(1, 1)))
glam_alloc_9(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(Inf, glam_buffer(fill(Float64(Inf), 0))), d2, glam_index_buffer(zeros(Int64, d1 + 1)), glam_index_buffer(Int64[])), d1))
const GLAM_POOL_9 = glam_pool(typeof(glam_alloc_9(1, 1)))

function multi_source_sssp(G, S)
    local D, _ok_17179, _condition_17180, __ok_17179_local_17231, _delta_17147, _start_17148, _ok_17158, _condition_17178, __delta_17147_local_17254, __start_17148_local_17257, __ok_17158_local_17260, _bucket_17159, _remaining_17160, _condition_17166, _lo_17161, _hi_17162, _D_bucket_17149, _changed_17181, __D_bucket_17149_prev_17193, _D_reached_17163, __lo_17161_local_17391, __hi_17162_local_17394, __changed_17181_local_17397, _active_17194, __lo_17161_local_17481, __hi_17162_local_17484, __changed_17181_local_17487, __bucket_17159_local_17426, __start_17148_local_17429, __delta_17147_local_17432, __remaining_17160_local_17435, _G_L_17152, _G_H_17155, _bucket_17167, _remaining_17168, _condition_17177, __delta_17147_local_17321, _lo_17169, _hi_17170, _changed_17185, __D_bucket_17149_prev_17195, _D_reached_17171, __lo_17169_local_17565, __hi_17170_local_17568, __changed_17185_local_17571, _active_17196, __lo_17169_local_17682, __hi_17170_local_17685, __changed_17185_local_17688, _D_reached_heavy_17174, __lo_17169_local_17617, __hi_17170_local_17620, __bucket_17167_local_17623, __start_17148_local_17626, __delta_17147_local_17629, __remaining_17168_local_17632, _changed_17189, _D_prev_17197, D_new, __changed_17189_local_17718, _active_17198, __changed_17189_local_17754
    glam_args = (G, S, )
    D = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(S, 0), finch_size(S, 1), ))
    _ok_17179 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _condition_17180 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    __ok_17179_local_17231 = Finch.Scalar{true, Bool}(true)
    (_condition_17180, D, G, ) = kernel_112c53a71d754a11bd69fbb3bbfd0347(S, G, D, _ok_17179, _condition_17180, __ok_17179_local_17231, finch_size(S, 0), finch_size(S, 1), finch_size(G, 0), finch_size(G, 1))
    __ok_17179_local_17231 = glam_release!(__ok_17179_local_17231, glam_args)
    _ok_17179 = glam_release!(_ok_17179, glam_args)
    if _condition_17180[]
        _condition_17180 = glam_release!(_condition_17180, glam_args)
        _delta_17147 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _start_17148 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
        _ok_17158 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _condition_17178 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        __delta_17147_local_17254 = Finch.Scalar{0.0, Float64}(0.0)
        __start_17148_local_17257 = Finch.Scalar{Inf, Float64}(Inf)
        __ok_17158_local_17260 = Finch.Scalar{true, Bool}(true)
        (_condition_17178, _delta_17147, _start_17148, D, G, ) = kernel_a657be0be4e745d08118c05c787d971d(D, G, _delta_17147, _start_17148, _ok_17158, _condition_17178, __delta_17147_local_17254, __start_17148_local_17257, __ok_17158_local_17260, finch_size(D, 0), finch_size(D, 1), finch_size(G, 0), finch_size(G, 1))
        __delta_17147_local_17254 = glam_release!(__delta_17147_local_17254, glam_args)
        __ok_17158_local_17260 = glam_release!(__ok_17158_local_17260, glam_args)
        __start_17148_local_17257 = glam_release!(__start_17148_local_17257, glam_args)
        _ok_17158 = glam_release!(_ok_17158, glam_args)
        if _condition_17178[]
            _condition_17178 = glam_release!(_condition_17178, glam_args)
            _bucket_17159 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _remaining_17160 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _condition_17166 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_bucket_17159, _condition_17166, _delta_17147, _start_17148, D, G, ) = kernel_f0704ee1da12406c9b8a4d25a77a75cb(_delta_17147, _start_17148, D, G, _bucket_17159, _remaining_17160, _condition_17166)
            _remaining_17160 = glam_release!(_remaining_17160, glam_args)
            while _condition_17166[]
                _condition_17166 = glam_release!(_condition_17166, glam_args)
                _lo_17161 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_17162 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _D_bucket_17149 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                _changed_17181 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_D_bucket_17149, _bucket_17159, _changed_17181, _delta_17147, _hi_17162, _lo_17161, _start_17148, D, G, ) = kernel_e153b4b454dd4de7942b8b748a4d089c(_start_17148, _bucket_17159, _delta_17147, D, G, _lo_17161, _hi_17162, _D_bucket_17149, _changed_17181, finch_size(D, 0), finch_size(D, 1))
                while _changed_17181[]
                    _changed_17181 = glam_release!(_changed_17181, glam_args)
                    __D_bucket_17149_prev_17193 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                    _D_reached_17163 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), finch_size(D, 1), ))
                    _changed_17181 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __lo_17161_local_17391 = Finch.Scalar{0.0, Float64}(0.0)
                    __hi_17162_local_17394 = Finch.Scalar{0.0, Float64}(0.0)
                    __changed_17181_local_17397 = Finch.Scalar{false, Bool}(false)
                    (__D_bucket_17149_prev_17193, _D_bucket_17149, _D_reached_17163, _bucket_17159, _changed_17181, _delta_17147, _hi_17162, _lo_17161, _start_17148, G, ) = kernel_8ca677f0f8fc44aea25bddf5ef22da5f(D, _lo_17161, _hi_17162, G, _D_bucket_17149, _bucket_17159, _delta_17147, _start_17148, __D_bucket_17149_prev_17193, _D_reached_17163, _changed_17181, __lo_17161_local_17391, __hi_17162_local_17394, __changed_17181_local_17397, finch_size(D, 0), finch_size(D, 1))
                    __changed_17181_local_17397 = glam_release!(__changed_17181_local_17397, glam_args)
                    __hi_17162_local_17394 = glam_release!(__hi_17162_local_17394, glam_args)
                    __lo_17161_local_17391 = glam_release!(__lo_17161_local_17391, glam_args)
                    D = glam_release!(D, glam_args)
                    while _changed_17181[]
                        _changed_17181 = glam_release!(_changed_17181, glam_args)
                        _active_17194 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_D_reached_17163, 0), finch_size(_D_reached_17163, 1), ))
                        _changed_17181 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __lo_17161_local_17481 = Finch.Scalar{0.0, Float64}(0.0)
                        __hi_17162_local_17484 = Finch.Scalar{0.0, Float64}(0.0)
                        __changed_17181_local_17487 = Finch.Scalar{false, Bool}(false)
                        (__D_bucket_17149_prev_17193, _D_bucket_17149, _D_reached_17163, _bucket_17159, _changed_17181, _delta_17147, _hi_17162, _lo_17161, _start_17148, G, ) = kernel_bf0fda0c74c44e69bb597f217def3aac(_D_reached_17163, __D_bucket_17149_prev_17193, _D_bucket_17149, _lo_17161, _hi_17162, G, _bucket_17159, _delta_17147, _start_17148, _active_17194, _changed_17181, __lo_17161_local_17481, __hi_17162_local_17484, __changed_17181_local_17487, finch_size(_D_reached_17163, 0), finch_size(_D_reached_17163, 1))
                        __changed_17181_local_17487 = glam_release!(__changed_17181_local_17487, glam_args)
                        __hi_17162_local_17484 = glam_release!(__hi_17162_local_17484, glam_args)
                        __lo_17161_local_17481 = glam_release!(__lo_17161_local_17481, glam_args)
                        _active_17194 = glam_release!(_active_17194, glam_args)
                    end
                    _changed_17181 = glam_release!(_changed_17181, glam_args)
                    break
                end
                _changed_17181 = glam_release!(_changed_17181, glam_args)
                D = glam_release!(D, glam_args)
                D = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_17149, 0), finch_size(_D_bucket_17149, 1), ))
                _remaining_17160 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _condition_17166 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __bucket_17159_local_17426 = Finch.Scalar{0, Int64}(0)
                __start_17148_local_17429 = Finch.Scalar{Inf, Float64}(Inf)
                __delta_17147_local_17432 = Finch.Scalar{0.0, Float64}(0.0)
                __remaining_17160_local_17435 = Finch.Scalar{0, Int64}(0)
                (_bucket_17159, _condition_17166, _delta_17147, _start_17148, D, G, ) = kernel_386c135d04b041c08eaabddb89df653f(_D_bucket_17149, _bucket_17159, _start_17148, _delta_17147, G, D, _remaining_17160, _condition_17166, __bucket_17159_local_17426, __start_17148_local_17429, __delta_17147_local_17432, __remaining_17160_local_17435, finch_size(_D_bucket_17149, 0), finch_size(_D_bucket_17149, 1))
                __bucket_17159_local_17426 = glam_release!(__bucket_17159_local_17426, glam_args)
                __delta_17147_local_17432 = glam_release!(__delta_17147_local_17432, glam_args)
                __remaining_17160_local_17435 = glam_release!(__remaining_17160_local_17435, glam_args)
                __start_17148_local_17429 = glam_release!(__start_17148_local_17429, glam_args)
                _D_bucket_17149 = glam_release!(_D_bucket_17149, glam_args)
                _hi_17162 = glam_release!(_hi_17162, glam_args)
                _lo_17161 = glam_release!(_lo_17161, glam_args)
                _remaining_17160 = glam_release!(_remaining_17160, glam_args)
            end
            _condition_17166 = glam_release!(_condition_17166, glam_args)
            _bucket_17159 = glam_release!(_bucket_17159, glam_args)
            _delta_17147 = glam_release!(_delta_17147, glam_args)
            _start_17148 = glam_release!(_start_17148, glam_args)
        else
            _condition_17178 = glam_release!(_condition_17178, glam_args)
            _G_L_17152 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(G, 0), finch_size(G, 1), ))
            _G_H_17155 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(G, 0), finch_size(G, 1), ))
            _bucket_17167 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _remaining_17168 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _condition_17177 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            __delta_17147_local_17321 = Finch.Scalar{0.0, Float64}(0.0)
            (_G_H_17155, _G_L_17152, _bucket_17167, _condition_17177, _delta_17147, _start_17148, D, ) = kernel_092a593b2aaf4531b775542088baa7f4(_delta_17147, G, _start_17148, D, _G_L_17152, _G_H_17155, _bucket_17167, _remaining_17168, _condition_17177, __delta_17147_local_17321, finch_size(G, 0), finch_size(G, 1))
            __delta_17147_local_17321 = glam_release!(__delta_17147_local_17321, glam_args)
            _remaining_17168 = glam_release!(_remaining_17168, glam_args)
            while _condition_17177[]
                _condition_17177 = glam_release!(_condition_17177, glam_args)
                _lo_17169 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_17170 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _D_bucket_17149 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                _changed_17185 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_D_bucket_17149, _G_H_17155, _G_L_17152, _bucket_17167, _changed_17185, _delta_17147, _hi_17170, _lo_17169, _start_17148, D, ) = kernel_721b183dcd934db3ba827460b74f8d35(_start_17148, _bucket_17167, _delta_17147, D, _G_H_17155, _G_L_17152, _lo_17169, _hi_17170, _D_bucket_17149, _changed_17185, finch_size(D, 0), finch_size(D, 1))
                while _changed_17185[]
                    _changed_17185 = glam_release!(_changed_17185, glam_args)
                    __D_bucket_17149_prev_17195 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                    _D_reached_17171 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), finch_size(D, 1), ))
                    _changed_17185 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __lo_17169_local_17565 = Finch.Scalar{0.0, Float64}(0.0)
                    __hi_17170_local_17568 = Finch.Scalar{0.0, Float64}(0.0)
                    __changed_17185_local_17571 = Finch.Scalar{false, Bool}(false)
                    (__D_bucket_17149_prev_17195, _D_bucket_17149, _D_reached_17171, _G_H_17155, _G_L_17152, _bucket_17167, _changed_17185, _delta_17147, _hi_17170, _lo_17169, _start_17148, ) = kernel_c59d578f0f8d4f0c800870b5a18ce577(D, _lo_17169, _hi_17170, _G_L_17152, _D_bucket_17149, _G_H_17155, _bucket_17167, _delta_17147, _start_17148, __D_bucket_17149_prev_17195, _D_reached_17171, _changed_17185, __lo_17169_local_17565, __hi_17170_local_17568, __changed_17185_local_17571, finch_size(D, 0), finch_size(D, 1))
                    __changed_17185_local_17571 = glam_release!(__changed_17185_local_17571, glam_args)
                    __hi_17170_local_17568 = glam_release!(__hi_17170_local_17568, glam_args)
                    __lo_17169_local_17565 = glam_release!(__lo_17169_local_17565, glam_args)
                    D = glam_release!(D, glam_args)
                    while _changed_17185[]
                        _changed_17185 = glam_release!(_changed_17185, glam_args)
                        _active_17196 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_D_reached_17171, 0), finch_size(_D_reached_17171, 1), ))
                        _changed_17185 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __lo_17169_local_17682 = Finch.Scalar{0.0, Float64}(0.0)
                        __hi_17170_local_17685 = Finch.Scalar{0.0, Float64}(0.0)
                        __changed_17185_local_17688 = Finch.Scalar{false, Bool}(false)
                        (__D_bucket_17149_prev_17195, _D_bucket_17149, _D_reached_17171, _G_H_17155, _G_L_17152, _bucket_17167, _changed_17185, _delta_17147, _hi_17170, _lo_17169, _start_17148, ) = kernel_75d0524bef17457fac08f70e8af3af5b(_D_reached_17171, __D_bucket_17149_prev_17195, _D_bucket_17149, _lo_17169, _hi_17170, _G_L_17152, _G_H_17155, _bucket_17167, _delta_17147, _start_17148, _active_17196, _changed_17185, __lo_17169_local_17682, __hi_17170_local_17685, __changed_17185_local_17688, finch_size(_D_reached_17171, 0), finch_size(_D_reached_17171, 1))
                        __changed_17185_local_17688 = glam_release!(__changed_17185_local_17688, glam_args)
                        __hi_17170_local_17685 = glam_release!(__hi_17170_local_17685, glam_args)
                        __lo_17169_local_17682 = glam_release!(__lo_17169_local_17682, glam_args)
                        _active_17196 = glam_release!(_active_17196, glam_args)
                    end
                    _changed_17185 = glam_release!(_changed_17185, glam_args)
                    break
                end
                _changed_17185 = glam_release!(_changed_17185, glam_args)
                D = glam_release!(D, glam_args)
                D = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_17149, 0), finch_size(_D_bucket_17149, 1), ))
                _D_reached_heavy_17174 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_17149, 0), finch_size(_D_bucket_17149, 1), ))
                _remaining_17168 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _condition_17177 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __lo_17169_local_17617 = Finch.Scalar{0.0, Float64}(0.0)
                __hi_17170_local_17620 = Finch.Scalar{0.0, Float64}(0.0)
                __bucket_17167_local_17623 = Finch.Scalar{0, Int64}(0)
                __start_17148_local_17626 = Finch.Scalar{Inf, Float64}(Inf)
                __delta_17147_local_17629 = Finch.Scalar{0.0, Float64}(0.0)
                __remaining_17168_local_17632 = Finch.Scalar{0, Int64}(0)
                (_G_H_17155, _G_L_17152, _bucket_17167, _condition_17177, _delta_17147, _start_17148, D, ) = kernel_85bf660b66c1471ba75fe32340e0ad1a(_D_bucket_17149, _lo_17169, _hi_17170, _G_H_17155, _bucket_17167, _start_17148, _delta_17147, _G_L_17152, D, _D_reached_heavy_17174, _remaining_17168, _condition_17177, __lo_17169_local_17617, __hi_17170_local_17620, __bucket_17167_local_17623, __start_17148_local_17626, __delta_17147_local_17629, __remaining_17168_local_17632, finch_size(_D_bucket_17149, 0), finch_size(_D_bucket_17149, 1))
                __bucket_17167_local_17623 = glam_release!(__bucket_17167_local_17623, glam_args)
                __delta_17147_local_17629 = glam_release!(__delta_17147_local_17629, glam_args)
                __hi_17170_local_17620 = glam_release!(__hi_17170_local_17620, glam_args)
                __lo_17169_local_17617 = glam_release!(__lo_17169_local_17617, glam_args)
                __remaining_17168_local_17632 = glam_release!(__remaining_17168_local_17632, glam_args)
                __start_17148_local_17626 = glam_release!(__start_17148_local_17626, glam_args)
                _D_bucket_17149 = glam_release!(_D_bucket_17149, glam_args)
                _D_reached_heavy_17174 = glam_release!(_D_reached_heavy_17174, glam_args)
                _hi_17170 = glam_release!(_hi_17170, glam_args)
                _lo_17169 = glam_release!(_lo_17169, glam_args)
                _remaining_17168 = glam_release!(_remaining_17168, glam_args)
            end
            _condition_17177 = glam_release!(_condition_17177, glam_args)
            _G_H_17155 = glam_release!(_G_H_17155, glam_args)
            _G_L_17152 = glam_release!(_G_L_17152, glam_args)
            _bucket_17167 = glam_release!(_bucket_17167, glam_args)
            _delta_17147 = glam_release!(_delta_17147, glam_args)
            _start_17148 = glam_release!(_start_17148, glam_args)
        end
    else
        _condition_17180 = glam_release!(_condition_17180, glam_args)
        _changed_17189 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_changed_17189, D, G, ) = kernel_f7f862a32e3a41c7b6819219a36c9acc(D, G, _changed_17189)
        while _changed_17189[]
            _changed_17189 = glam_release!(_changed_17189, glam_args)
            _D_prev_17197 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
            D_new = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), finch_size(D, 1), ))
            _changed_17189 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            __changed_17189_local_17718 = Finch.Scalar{false, Bool}(false)
            (_D_prev_17197, _changed_17189, D, D_new, G, ) = kernel_6fd3fc027f944465a9b19846332c124c(D, G, _D_prev_17197, D_new, _changed_17189, __changed_17189_local_17718, finch_size(D, 0), finch_size(D, 1))
            __changed_17189_local_17718 = glam_release!(__changed_17189_local_17718, glam_args)
            while _changed_17189[]
                _changed_17189 = glam_release!(_changed_17189, glam_args)
                _active_17198 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(D_new, 0), finch_size(D_new, 1), ))
                _changed_17189 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __changed_17189_local_17754 = Finch.Scalar{false, Bool}(false)
                (_D_prev_17197, _changed_17189, D, D_new, G, ) = kernel_4085a1cfaa9e4d07bec46e463c168868(D_new, _D_prev_17197, D, G, _active_17198, _changed_17189, __changed_17189_local_17754, finch_size(D_new, 0), finch_size(D_new, 1))
                __changed_17189_local_17754 = glam_release!(__changed_17189_local_17754, glam_args)
                _active_17198 = glam_release!(_active_17198, glam_args)
            end
            _changed_17189 = glam_release!(_changed_17189, glam_args)
            break
        end
        _changed_17189 = glam_release!(_changed_17189, glam_args)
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
