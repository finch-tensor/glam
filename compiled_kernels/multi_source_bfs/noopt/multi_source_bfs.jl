module Glam_multi_source_bfs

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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: G, frontier, level, level_idx, nonempty, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v7 = 1
        v8 = 1
        v9 = 1
        v10 = 1
    Finch.@finch_kernel function kernel_2fdb17637a9b4a6183f54b0ae37b4e04(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v4 .= false
        for v17 = 1:v7
            for v18 = 1:v8
                let v19 = v0[v18,v17]
                    if !isequal(v19,false)
                        v4[v18,v17] <<Finch.initwrite(false)>>= v19
                    end
                end
            end
        end
        for v20 = 1:v9
            for v21 = 1:v10
                v1[v21,v20] := true
            end
        end
        v5[] := 1
        v6[] := true
        return v2,v4,v3,v5,v6,v1
    end
end)

# block kernel 1
# arguments: #frontier#11020 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#11024 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#11027 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier#11020, #frontier_alt#11024, #frontier_in_dense#11027, G, frontier, level, level_idx, nonempty, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
    Finch.@finch_kernel function kernel_02f5b91c5ba14a389b890ca676876b35(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v8[] := false
        return v0,v1,v8,v2,v3,v4,v5,v6,v7
    end
end)

# block kernel 2
# arguments: ##frontier#11020_alt#11040 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#11020 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#11024 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#11027 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#11020_in_dense#11043 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#11020_alt#11040, ##frontier#11020_in_dense#11043, #frontier#11020, #frontier_alt#11024, #frontier_in_dense#11027, G, frontier, level, level_idx, nonempty, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
    Finch.@finch_kernel function kernel_5b4814ab7d48402aafca7e409d037155(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10[] := false
        return v0,v10,v1,v2,v3,v4,v5,v6,v7,v8,v9
    end
end)

# block kernel 3
# arguments: level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), #frontier_alt#11024 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#11020_alt#11040 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_stored#11051 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#11052 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#11066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#11067 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#11020 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #level_idx_local#11211 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##frontier#11020_alt#11040, #G_stored#11051, #G_stored#11052, #G_stored#11066, #G_stored#11067, #frontier#11020, #frontier_alt#11024, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_acce705e23e54e309acc5e8e341ccb8a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v12 .= 0
        v12[] := v2[]
        for v27 = 1:v13
            for v28 = 1:v14
                let v29 = v1[v28,v27]
                    v0[v28,v27] |= (v29 * v12[])
                    v3[v28,v27] <<Finch.logical_and>>= iszero(v29)
                end
            end
        end
        return v4,v5,v6,v7,v8,v9,v1,v10,v11,v0,v2,v3
    end
end)

# block kernel 4
# arguments: ##frontier_alt#11024_stored#11048 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#11049 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#11024_stored#11050 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#11051 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#11052 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#11053 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#11020_alt#11040_size#11046 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#11020_alt#11040_size#11047 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#11020_alt#11040 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_stored#11066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#11067 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#11020 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#11024 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#11020_est#11054 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#11020_use_dense#11045 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#11020_alt#11040, ##frontier#11020_use_dense#11045, #G_stored#11051, #G_stored#11052, #G_stored#11066, #G_stored#11067, #frontier#11020, #frontier_alt#11024, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])), 1), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v19 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
    Finch.@finch_kernel function kernel_2c4f28cd30d849a29ea3bde59468ae50(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v18[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1)),(v6[] * v7[]))
        v19[] := (v18[] > (0.04 * (v6[] * v7[])))
        return v8,v19,v3,v4,v9,v10,v11,v12,v13,v14,v15,v16,v17
    end
end)

# block kernel 5
# arguments: #frontier_alt#11024 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_stored#11051 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#11052 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#11066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#11067 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#11020 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#11020_alt#11040 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ###frontier#11020_alt#11040_nnz_count#11044 :: FiberTensorFType(ElementLevelFType(fv=0)), ####frontier#11020_alt#11040_nnz_count#11044_local#11358 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##frontier#11020_alt#11040, #G_stored#11051, #G_stored#11052, #G_stored#11066, #G_stored#11067, #frontier#11020, #frontier_alt#11024, G, frontier, level, level_idx, unvisited, ###frontier#11020_alt#11040_nnz_count#11044
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = 1
        v15 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_bbb70b0105ad48718ff767132c618434(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17)
        v11 .= false
        for v28 = 1:v14
            for v29 = 1:v15
                let v30 = v0[v29,v28]
                    if !isequal(v30,false)
                        for v31 = 1:v17
                            v11[v31,v28] <<Finch.logical_or>>= Finch.logical_and(Finch.logical_and(v30,v1[v31,v29]),v2[v31,v28])
                        end
                    end
                end
            end
        end
        v13 .= 0
        for v32 = 1:v14
            for v33 = 1:v17
                v13[] += !isequal(v11[v33,v32],false)
            end
        end
        v12 .= 0
        v12[] := v13[]
        return v11,v3,v4,v5,v6,v7,v0,v1,v8,v9,v10,v2,v12
    end
end)

# block kernel 6
# arguments: ###frontier#11020_alt#11040_stored#11055 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#11020_alt#11040_stored#11056 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#11020_alt#11040_size#11057 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#11020_alt#11040_size#11058 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#11020_alt#11040 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_stored#11051 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#11052 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#11066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#11067 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#11020 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#11024 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#11020_use_dense#11045 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#11020_to_sparse#11059 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#11020_alt#11040, ##frontier#11020_to_sparse#11059, ##frontier#11020_use_dense#11045, #G_stored#11051, #G_stored#11052, #G_stored#11066, #G_stored#11067, #frontier#11020, #frontier_alt#11024, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v17 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
    Finch.@finch_kernel function kernel_b649e0ee26134253ba2871b9508bb947(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= iszero(v16[])
        return v4,v17,v16,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 7
# arguments: ##frontier#11020_alt#11040 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#11020_use_dense#11045 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#11051 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#11052 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#11066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#11067 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#11024 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#11020 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#11020_alt#11040, ##frontier#11020_use_dense#11045, #G_stored#11051, #G_stored#11052, #G_stored#11066, #G_stored#11067, #frontier#11020, #frontier_alt#11024, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v13 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_8ba10096088443ceb4879de71a2d1122(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v12 .= false
        for v27 = 1:v13
            for v28 = 1:v14
                let v29 = v0[v28,v27]
                    if !isequal(v29,false)
                        v12[v28,v27] <<Finch.initwrite(false)>>= v29
                    end
                end
            end
        end
        return v0,v1,v2,v3,v4,v5,v12,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 8
# arguments: #frontier_alt#11024 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#11020_alt#11040 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#11020_use_dense#11045 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#11051 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#11052 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#11066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#11067 :: FiberTensorFType(ElementLevelFType(fv=0.0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#11020 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#11020_alt#11040, ##frontier#11020_use_dense#11045, #G_stored#11051, #G_stored#11052, #G_stored#11066, #G_stored#11067, #frontier#11020, #frontier_alt#11024, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v13 = 1
        v14 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_c1d12311c5c14bbe96087f0f7d949f4e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16)
        v12 .= false
        for v27 = 1:v13
            for v28 = 1:v14
                let v29 = v0[v28,v27]
                    if !isequal(v29,false)
                        for v30 = 1:v16
                            let v31 = v2[v30,v27]
                                let v32 = v1[v30,v28]
                                    if !isequal(Finch.logical_and(Finch.logical_and(v29,v32),v31),false)
                                        v12[v30,v27] <<Finch.logical_or>>= Finch.logical_and(Finch.logical_and(v29,v32),v31)
                                    end
                                end
                            end
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v12,v0,v1,v9,v10,v11,v2
    end
end)

# block kernel 9
# arguments: ##frontier#11020_use_dense#11045 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#11020_alt#11040 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_stored#11051 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#11052 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#11066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#11067 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#11020 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#11024 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#11020_in_dense#11043 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#11020_alt#11040, ##frontier#11020_in_dense#11043, #G_stored#11051, #G_stored#11052, #G_stored#11066, #G_stored#11067, #frontier#11020, #frontier_alt#11024, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
    Finch.@finch_kernel function kernel_0c6ef7f152be436682b2d62a0c25031b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= v0[]
        return v1,v13,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 10
# arguments: level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#11020_alt#11040 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_stored#11051 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#11052 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#11066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#11067 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#11020 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#11024 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #level_idx_local#11256 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##frontier#11020_alt#11040, #G_stored#11051, #G_stored#11052, #G_stored#11066, #G_stored#11067, #frontier#11020, #frontier_alt#11024, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_5e589190f4494031a19f148d40c9ab32(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v12 .= 0
        v12[] := v2[]
        for v27 = 1:v13
            for v28 = 1:v14
                let v29 = v1[v28,v27]
                    v0[v28,v27] |= (v29 * v12[])
                    v3[v28,v27] <<Finch.logical_and>>= iszero(v29)
                end
            end
        end
        return v4,v5,v6,v7,v8,v9,v10,v11,v1,v0,v2,v3
    end
end)

# block kernel 11
# arguments: #frontier_stored#11063 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#11064 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#11065 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#11066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#11067 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#11068 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#11020_alt#11040_size#11061 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#11020_alt#11040_size#11062 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#11020_alt#11040 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_stored#11051 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#11052 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#11020 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#11024 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#11020_est#11069 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#11020_use_dense#11060 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#11020_alt#11040, ##frontier#11020_use_dense#11060, #G_stored#11051, #G_stored#11052, #G_stored#11066, #G_stored#11067, #frontier#11020, #frontier_alt#11024, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])), 1), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v19 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
    Finch.@finch_kernel function kernel_2d42bc855cf141eba62b749273b0cd06(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v18[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1)),(v6[] * v7[]))
        v19[] := (v18[] > (0.04 * (v6[] * v7[])))
        return v8,v19,v9,v10,v3,v4,v11,v12,v13,v14,v15,v16,v17
    end
end)

# block kernel 12
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_stored#11051 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#11052 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#11066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#11067 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#11020 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#11024 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#11020_alt#11040 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ###frontier#11020_alt#11040_nnz_count#11044 :: FiberTensorFType(ElementLevelFType(fv=0)), ####frontier#11020_alt#11040_nnz_count#11044_local#11637 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##frontier#11020_alt#11040, #G_stored#11051, #G_stored#11052, #G_stored#11066, #G_stored#11067, #frontier#11020, #frontier_alt#11024, G, frontier, level, level_idx, unvisited, ###frontier#11020_alt#11040_nnz_count#11044
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = 1
        v15 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_d1f24c5c52cb403c8b199f3cded3d660(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17)
        v11 .= false
        for v28 = 1:v14
            for v29 = 1:v15
                let v30 = v0[v29,v28]
                    if !isequal(v30,false)
                        for v31 = 1:v17
                            v11[v31,v28] <<Finch.logical_or>>= Finch.logical_and(Finch.logical_and(v30,v1[v31,v29]),v2[v31,v28])
                        end
                    end
                end
            end
        end
        v13 .= 0
        for v32 = 1:v14
            for v33 = 1:v17
                v13[] += !isequal(v11[v33,v32],false)
            end
        end
        v12 .= 0
        v12[] := v13[]
        return v11,v3,v4,v5,v6,v7,v8,v1,v0,v9,v10,v2,v12
    end
end)

# block kernel 13
# arguments: ###frontier#11020_alt#11040_stored#11070 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#11020_alt#11040_stored#11071 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#11020_alt#11040_size#11072 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#11020_alt#11040_size#11073 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#11020_alt#11040 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_stored#11051 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#11052 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#11066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#11067 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#11020 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#11024 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#11020_use_dense#11060 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#11020_to_sparse#11074 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#11020_alt#11040, ##frontier#11020_to_sparse#11074, ##frontier#11020_use_dense#11060, #G_stored#11051, #G_stored#11052, #G_stored#11066, #G_stored#11067, #frontier#11020, #frontier_alt#11024, G, frontier, level, level_idx, unvisited
# reuses kernel_b649e0ee26134253ba2871b9508bb947

# block kernel 14
# arguments: ##frontier#11020_alt#11040 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#11020_use_dense#11060 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#11051 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#11052 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#11066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#11067 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#11024 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#11020 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#11020_alt#11040, ##frontier#11020_use_dense#11060, #G_stored#11051, #G_stored#11052, #G_stored#11066, #G_stored#11067, #frontier#11020, #frontier_alt#11024, G, frontier, level, level_idx, unvisited
# reuses kernel_8ba10096088443ceb4879de71a2d1122

# block kernel 15
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#11020_alt#11040 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#11020_use_dense#11060 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#11051 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#11052 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#11066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#11067 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#11024 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#11020 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#11020_alt#11040, ##frontier#11020_use_dense#11060, #G_stored#11051, #G_stored#11052, #G_stored#11066, #G_stored#11067, #frontier#11020, #frontier_alt#11024, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v13 = 1
        v14 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_52394ad3ba9a4c48964fec0f0ba89d7a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16)
        v12 .= false
        for v27 = 1:v13
            for v28 = 1:v14
                let v29 = v0[v28,v27]
                    if !isequal(v29,false)
                        for v30 = 1:v16
                            let v31 = v2[v30,v27]
                                let v32 = v1[v30,v28]
                                    if !isequal(Finch.logical_and(Finch.logical_and(v29,v32),v31),false)
                                        v12[v30,v27] <<Finch.logical_or>>= Finch.logical_and(Finch.logical_and(v29,v32),v31)
                                    end
                                end
                            end
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v12,v9,v1,v0,v10,v11,v2
    end
end)

# block kernel 16
# arguments: ##frontier#11020_use_dense#11060 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#11020_alt#11040 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_stored#11051 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#11052 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#11066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#11067 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#11020 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#11024 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#11020_in_dense#11043 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#11020_alt#11040, ##frontier#11020_in_dense#11043, #G_stored#11051, #G_stored#11052, #G_stored#11066, #G_stored#11067, #frontier#11020, #frontier_alt#11024, G, frontier, level, level_idx, unvisited
# reuses kernel_0c6ef7f152be436682b2d62a0c25031b

# block kernel 17
# arguments: ##frontier#11020_stored#11032 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#11020_stored#11033 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#11024_size#11030 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#11024_size#11031 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#11020_alt#11040 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#11020_in_dense#11043 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#11051 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#11052 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#11066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#11067 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#11020 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#11024 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_est#11034 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#11029 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#11020_alt#11040, ##frontier#11020_in_dense#11043, #G_stored#11051, #G_stored#11052, #G_stored#11066, #G_stored#11067, #frontier#11020, #frontier_alt#11024, #frontier_use_dense#11029, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])), 1), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v18 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
    Finch.@finch_kernel function kernel_e072d7aeb18c481abb5bbb891f46e54f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17[] := min((max(v0[],1) * max(v1[],1)),(v2[] * v3[]))
        v18[] := (v17[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v6,v7,v8,v9,v10,v11,v18,v12,v13,v14,v15,v16
    end
end)

# block kernel 18
# arguments: ##frontier#11020_alt#11040 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#11020_in_dense#11043 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#11051 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#11052 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#11066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#11067 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#11020 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#11024 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier_alt#11024_nnz_count#11028 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier_alt#11024_nnz_count#11028_local#11957 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##frontier#11020_alt#11040, ##frontier#11020_in_dense#11043, #G_stored#11051, #G_stored#11052, #G_stored#11066, #G_stored#11067, #frontier#11020, #frontier_alt#11024, G, frontier, level, level_idx, unvisited, ##frontier_alt#11024_nnz_count#11028
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_54d1d820b41b4dbcbac15f3db843cd66(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v12 .= false
        v14 .= 0
        for v29 = 1:v15
            for v30 = 1:v16
                let v31 = v0[v30,v29]
                    v12[v30,v29] <<Finch.initwrite(false)>>= v31
                    v14[] += !isequal(v31,false)
                end
            end
        end
        v13 .= 0
        v13[] := v14[]
        return v0,v1,v2,v3,v4,v5,v6,v12,v7,v8,v9,v10,v11,v13
    end
end)

# block kernel 19
# arguments: ##frontier_alt#11024_stored#11035 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#11024_stored#11036 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#11024_size#11037 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#11024_size#11038 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#11020_alt#11040 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#11020_in_dense#11043 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#11051 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#11052 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#11066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#11067 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#11020 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#11024 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#11029 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#11039 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#11020_alt#11040, ##frontier#11020_in_dense#11043, #G_stored#11051, #G_stored#11052, #G_stored#11066, #G_stored#11067, #frontier#11020, #frontier_alt#11024, #frontier_to_sparse#11039, #frontier_use_dense#11029, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])), 1), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v18 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
    Finch.@finch_kernel function kernel_6c098a7945094e3db83bedf827c599fa(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= iszero(v17[])
        return v4,v5,v6,v7,v8,v9,v10,v11,v18,v17,v12,v13,v14,v15,v16
    end
end)

# block kernel 20
# arguments: ##frontier#11020_alt#11040 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#11020_in_dense#11043 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#11051 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#11052 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#11066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#11067 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#11020 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#11024 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#11029 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#11020_alt#11040, ##frontier#11020_in_dense#11043, #G_stored#11051, #G_stored#11052, #G_stored#11066, #G_stored#11067, #frontier#11020, #frontier_alt#11024, #frontier_use_dense#11029, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v14 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_47e49f56d66b44a0b6e8ea3bfc11eec4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v13 .= false
        for v28 = 1:v14
            for v29 = 1:v15
                let v30 = v0[v29,v28]
                    if !isequal(v30,false)
                        v13[v29,v28] <<Finch.initwrite(false)>>= v30
                    end
                end
            end
        end
        return v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v13,v10,v11,v12
    end
end)

# block kernel 21
# arguments: ##frontier#11020_alt#11040 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#11020_in_dense#11043 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#11051 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#11052 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#11066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#11067 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#11020 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#11024 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#11029 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#11020_alt#11040, ##frontier#11020_in_dense#11043, #G_stored#11051, #G_stored#11052, #G_stored#11066, #G_stored#11067, #frontier#11020, #frontier_alt#11024, #frontier_use_dense#11029, G, frontier, level, level_idx, unvisited
# reuses kernel_47e49f56d66b44a0b6e8ea3bfc11eec4

# block kernel 22
# arguments: ##frontier#11020_stored#11032 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#11020_stored#11033 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#11024_size#11030 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#11024_size#11031 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#11020_alt#11040 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#11020_in_dense#11043 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#11051 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#11052 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#11066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#11067 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#11020 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#11024 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_est#11034 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#11029 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#11020_alt#11040, ##frontier#11020_in_dense#11043, #G_stored#11051, #G_stored#11052, #G_stored#11066, #G_stored#11067, #frontier#11020, #frontier_alt#11024, #frontier_use_dense#11029, G, frontier, level, level_idx, unvisited
# reuses kernel_e072d7aeb18c481abb5bbb891f46e54f

# block kernel 23
# arguments: #frontier#11020 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#11020_alt#11040 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#11020_in_dense#11043 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#11051 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#11052 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#11066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#11067 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#11024 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier_alt#11024_nnz_count#11028 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier_alt#11024_nnz_count#11028_local#12196 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##frontier#11020_alt#11040, ##frontier#11020_in_dense#11043, #G_stored#11051, #G_stored#11052, #G_stored#11066, #G_stored#11067, #frontier#11020, #frontier_alt#11024, G, frontier, level, level_idx, unvisited, ##frontier_alt#11024_nnz_count#11028
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_aba91e1d317c4ddbb8d7c97d6098ad8a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v12 .= false
        v14 .= 0
        for v29 = 1:v15
            for v30 = 1:v16
                let v31 = v0[v30,v29]
                    v12[v30,v29] <<Finch.initwrite(false)>>= v31
                    v14[] += !isequal(v31,false)
                end
            end
        end
        v13 .= 0
        v13[] := v14[]
        return v1,v2,v3,v4,v5,v6,v0,v12,v7,v8,v9,v10,v11,v13
    end
end)

# block kernel 24
# arguments: ##frontier_alt#11024_stored#11035 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#11024_stored#11036 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#11024_size#11037 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#11024_size#11038 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#11020_alt#11040 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#11020_in_dense#11043 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#11051 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#11052 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#11066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#11067 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#11020 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#11024 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#11029 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#11039 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#11020_alt#11040, ##frontier#11020_in_dense#11043, #G_stored#11051, #G_stored#11052, #G_stored#11066, #G_stored#11067, #frontier#11020, #frontier_alt#11024, #frontier_to_sparse#11039, #frontier_use_dense#11029, G, frontier, level, level_idx, unvisited
# reuses kernel_6c098a7945094e3db83bedf827c599fa

# block kernel 25
# arguments: #frontier_alt#11024 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#11020_alt#11040 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#11020_in_dense#11043 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#11051 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#11052 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#11066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#11067 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#11020 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#11029 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#11020_alt#11040, ##frontier#11020_in_dense#11043, #G_stored#11051, #G_stored#11052, #G_stored#11066, #G_stored#11067, #frontier#11020, #frontier_alt#11024, #frontier_use_dense#11029, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v14 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_60db45cd286a4e82ad9c09f14529cad8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v13 .= false
        for v28 = 1:v14
            for v29 = 1:v15
                let v30 = v0[v29,v28]
                    if !isequal(v30,false)
                        v13[v29,v28] <<Finch.initwrite(false)>>= v30
                    end
                end
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v0,v8,v9,v13,v10,v11,v12
    end
end)

# block kernel 26
# arguments: #frontier#11020 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#11020_alt#11040 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#11020_in_dense#11043 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#11051 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#11052 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#11066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#11067 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#11024 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#11029 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#11020_alt#11040, ##frontier#11020_in_dense#11043, #G_stored#11051, #G_stored#11052, #G_stored#11066, #G_stored#11067, #frontier#11020, #frontier_alt#11024, #frontier_use_dense#11029, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v14 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_27a2e9ae29554985baf01f4ebd68abaf(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v13 .= false
        for v28 = 1:v14
            for v29 = 1:v15
                let v30 = v0[v29,v28]
                    if !isequal(v30,false)
                        v13[v29,v28] <<Finch.initwrite(false)>>= v30
                    end
                end
            end
        end
        return v1,v2,v3,v4,v5,v6,v0,v7,v8,v9,v13,v10,v11,v12
    end
end)

# block kernel 27
# arguments: #frontier_use_dense#11029 :: FiberTensorFType(ElementLevelFType(fv=False)), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#11020_alt#11040 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#11020_in_dense#11043 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#11051 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#11052 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#11066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#11067 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#11020 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#11024 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#11027 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#11020_alt#11040, ##frontier#11020_in_dense#11043, #G_stored#11051, #G_stored#11052, #G_stored#11066, #G_stored#11067, #frontier#11020, #frontier_alt#11024, #frontier_in_dense#11027, #frontier_use_dense#11029, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
    Finch.@finch_kernel function kernel_dc85d82a6cb94e968ede91fc44f80975(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= v0[]
        v1[] += 1
        return v2,v3,v4,v5,v6,v7,v8,v9,v14,v0,v10,v11,v12,v1,v13
    end
end)

# block kernel 28
# arguments: #frontier_alt#11024 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#11020_alt#11040 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#11020_in_dense#11043 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#11051 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#11052 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#11066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#11067 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#11020 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#11027 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #nonempty_local#12385 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#11020_alt#11040, ##frontier#11020_in_dense#11043, #G_stored#11051, #G_stored#11052, #G_stored#11066, #G_stored#11067, #frontier#11020, #frontier_alt#11024, #frontier_in_dense#11027, G, frontier, level, level_idx, nonempty, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v15 = Finch.Scalar{false, Bool}(false)
        v16 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_15911936420847b791a8a48699e24708(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v15 .= false
        for v30 = 1:v16
            for v31 = 1:v17
                v15[] <<Finch.logical_or>>= v0[v31,v30]
            end
        end
        v14 .= false
        v14[] := v15[]
        return v1,v2,v3,v4,v5,v6,v7,v0,v8,v9,v10,v11,v12,v14,v13
    end
end)

# block kernel 29
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#11020_alt#11040 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#11020_in_dense#11043 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#11051 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#11052 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#11066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#11067 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#11020 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#11024 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#11027 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #nonempty_local#12434 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#11020_alt#11040, ##frontier#11020_in_dense#11043, #G_stored#11051, #G_stored#11052, #G_stored#11066, #G_stored#11067, #frontier#11020, #frontier_alt#11024, #frontier_in_dense#11027, G, frontier, level, level_idx, nonempty, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v15 = Finch.Scalar{false, Bool}(false)
        v16 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_88fbc2c80770471c843772c7d791c8ef(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v15 .= false
        for v30 = 1:v16
            for v31 = 1:v17
                v15[] <<Finch.logical_or>>= v0[v31,v30]
            end
        end
        v14 .= false
        v14[] := v15[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v0,v11,v12,v14,v13
    end
end)

glam_alloc_1(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, glam_buffer(fill(Bool(false), d1 * d2))), d2, glam_index_buffer(zeros(Int64, d1 + 1)), glam_buffer(zeros(Bool, d1 * d2)), glam_index_buffer(Int64[])), d1))
const GLAM_POOL_1 = glam_pool(typeof(glam_alloc_1(1, 1)))
glam_alloc_2() = Finch.Tensor(Finch.ElementLevel(0, glam_buffer(Vector{Int64}(undef, 1))))
const GLAM_POOL_2 = glam_pool(typeof(glam_alloc_2()))
glam_alloc_3() = Finch.Tensor(Finch.ElementLevel(false, glam_buffer(Vector{Bool}(undef, 1))))
const GLAM_POOL_3 = glam_pool(typeof(glam_alloc_3()))
glam_alloc_4() = Finch.Tensor(Finch.ElementLevel(0.0, glam_buffer(Vector{Float64}(undef, 1))))
const GLAM_POOL_4 = glam_pool(typeof(glam_alloc_4()))
glam_alloc_5(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, glam_buffer(Vector{Bool}(undef, d1 * d2))), d2), d1))
const GLAM_POOL_5 = glam_pool(typeof(glam_alloc_5(1, 1)))

function multi_source_bfs(G, S)
    local nS0, nG0, level, unvisited, frontier, level_idx, nonempty, _init_arg_11021, _init_arg_11022, _frontier_11020, _init_arg_11025, _init_arg_11026, _frontier_alt_11024, __frontier_alt_11024_nnz_count_11028, _frontier_in_dense_11027, _init_arg_11041, _init_arg_11042, __frontier_11020_alt_11040, ___frontier_11020_alt_11040_nnz_count_11044, __frontier_11020_in_dense_11043, _G_stored_11051, _G_stored_11052, _G_stored_11066, _G_stored_11067, _level_idx_local_11211, ___frontier_11020_alt_11040_size_11046, ___frontier_11020_alt_11040_size_11047, __frontier_alt_11024_stored_11048, _unvisited_stored_11049, __frontier_alt_11024_stored_11050, _unvisited_size_11053, __frontier_11020_est_11054, __frontier_11020_use_dense_11045, ____frontier_11020_alt_11040_nnz_count_11044_local_11358, ___frontier_11020_alt_11040_stored_11055, ___frontier_11020_alt_11040_stored_11056, ___frontier_11020_alt_11040_size_11057, ___frontier_11020_alt_11040_size_11058, __frontier_11020_to_sparse_11059, _level_idx_local_11256, ___frontier_11020_alt_11040_size_11061, ___frontier_11020_alt_11040_size_11062, _frontier_stored_11063, _unvisited_stored_11064, _frontier_stored_11065, _unvisited_size_11068, __frontier_11020_est_11069, __frontier_11020_use_dense_11060, ____frontier_11020_alt_11040_nnz_count_11044_local_11637, ___frontier_11020_alt_11040_stored_11070, ___frontier_11020_alt_11040_stored_11071, ___frontier_11020_alt_11040_size_11072, ___frontier_11020_alt_11040_size_11073, __frontier_11020_to_sparse_11074, __frontier_alt_11024_size_11030, __frontier_alt_11024_size_11031, __frontier_11020_stored_11032, __frontier_11020_stored_11033, _frontier_est_11034, _frontier_use_dense_11029, ___frontier_alt_11024_nnz_count_11028_local_11957, __frontier_alt_11024_stored_11035, __frontier_alt_11024_stored_11036, __frontier_alt_11024_size_11037, __frontier_alt_11024_size_11038, _frontier_to_sparse_11039, ___frontier_alt_11024_nnz_count_11028_local_12196, _nonempty_local_12385, _nonempty_local_12434
    glam_args = (G, S, )
    nS0 = glam_size(S, 0)
    nG0 = glam_size(G, 0)
    level = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, glam_buffer(fill(Int64(0), Int(nS0[]) * Int(nG0[])))), Int(nG0[])), Int(nS0[])))
    unvisited = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, glam_buffer(fill(Bool(false), Int(nS0[]) * Int(nG0[])))), Int(nG0[])), Int(nS0[])))
    nG0 = glam_release!(nG0, glam_args)
    nS0 = glam_release!(nS0, glam_args)
    frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(S, 0), finch_size(S, 1), ))
    level_idx = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_2fdb17637a9b4a6183f54b0ae37b4e04(S, unvisited, G, level, frontier, level_idx, nonempty, finch_size(S, 0), finch_size(S, 1), finch_size(unvisited, 0), finch_size(unvisited, 1))
    _init_arg_11021 = glam_size(frontier, 0)
    _init_arg_11022 = glam_size(frontier, 1)
    _frontier_11020 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, glam_buffer(fill(Bool(false), Int(_init_arg_11021[]) * Int(_init_arg_11022[])))), Int(_init_arg_11022[]), glam_index_buffer(zeros(Int64, Int(_init_arg_11021[]) + 1)), glam_buffer(zeros(Bool, Int(_init_arg_11021[]) * Int(_init_arg_11022[]))), glam_index_buffer(Int64[])), Int(_init_arg_11021[])))
    _init_arg_11021 = glam_release!(_init_arg_11021, glam_args)
    _init_arg_11022 = glam_release!(_init_arg_11022, glam_args)
    _init_arg_11025 = glam_size(frontier, 0)
    _init_arg_11026 = glam_size(frontier, 1)
    _frontier_alt_11024 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, glam_buffer(fill(Bool(false), Int(_init_arg_11025[]) * Int(_init_arg_11026[])))), Int(_init_arg_11026[])), Int(_init_arg_11025[])))
    _init_arg_11025 = glam_release!(_init_arg_11025, glam_args)
    _init_arg_11026 = glam_release!(_init_arg_11026, glam_args)
    __frontier_alt_11024_nnz_count_11028 = Finch.Tensor(Finch.ElementLevel(0, glam_buffer(fill(Int64(0), 1))))
    _frontier_in_dense_11027 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_frontier_11020, _frontier_alt_11024, _frontier_in_dense_11027, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_02f5b91c5ba14a389b890ca676876b35(_frontier_11020, _frontier_alt_11024, G, frontier, level, level_idx, nonempty, unvisited, _frontier_in_dense_11027)
    _init_arg_11041 = glam_size(_frontier_11020, 0)
    _init_arg_11042 = glam_size(_frontier_11020, 1)
    __frontier_11020_alt_11040 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, glam_buffer(fill(Bool(false), Int(_init_arg_11041[]) * Int(_init_arg_11042[])))), Int(_init_arg_11042[])), Int(_init_arg_11041[])))
    _init_arg_11041 = glam_release!(_init_arg_11041, glam_args)
    _init_arg_11042 = glam_release!(_init_arg_11042, glam_args)
    ___frontier_11020_alt_11040_nnz_count_11044 = Finch.Tensor(Finch.ElementLevel(0, glam_buffer(fill(Int64(0), 1))))
    __frontier_11020_in_dense_11043 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__frontier_11020_alt_11040, __frontier_11020_in_dense_11043, _frontier_11020, _frontier_alt_11024, _frontier_in_dense_11027, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_5b4814ab7d48402aafca7e409d037155(__frontier_11020_alt_11040, _frontier_11020, _frontier_alt_11024, _frontier_in_dense_11027, G, frontier, level, level_idx, nonempty, unvisited, __frontier_11020_in_dense_11043)
    _G_stored_11051 = glam_dimension_size(G, 0)
    _G_stored_11052 = glam_dimension_size(G, 1)
    _G_stored_11066 = glam_dimension_size(G, 0)
    _G_stored_11067 = glam_dimension_size(G, 1)
    while nonempty[]
        nonempty = glam_release!(nonempty, glam_args)
        __frontier_11020_in_dense_11043 = glam_release!(__frontier_11020_in_dense_11043, glam_args)
        if _frontier_in_dense_11027[]
            _frontier_in_dense_11027 = glam_release!(_frontier_in_dense_11027, glam_args)
            _level_idx_local_11211 = Finch.Scalar{0, Int64}(0)
            (__frontier_11020_alt_11040, _G_stored_11051, _G_stored_11052, _G_stored_11066, _G_stored_11067, _frontier_11020, _frontier_alt_11024, G, frontier, level, level_idx, unvisited, ) = kernel_acce705e23e54e309acc5e8e341ccb8a(level, _frontier_alt_11024, level_idx, unvisited, __frontier_11020_alt_11040, _G_stored_11051, _G_stored_11052, _G_stored_11066, _G_stored_11067, _frontier_11020, G, frontier, _level_idx_local_11211, finch_size(level, 0), finch_size(level, 1))
            _level_idx_local_11211 = glam_release!(_level_idx_local_11211, glam_args)
            ___frontier_11020_alt_11040_size_11046 = glam_size(__frontier_11020_alt_11040, 0)
            ___frontier_11020_alt_11040_size_11047 = glam_size(__frontier_11020_alt_11040, 1)
            __frontier_alt_11024_stored_11048 = glam_nnz(_frontier_alt_11024, __frontier_alt_11024_nnz_count_11028, 0)
            _unvisited_stored_11049 = glam_dimension_size(unvisited, 0)
            __frontier_alt_11024_stored_11050 = glam_nnz(_frontier_alt_11024, __frontier_alt_11024_nnz_count_11028, 1)
            _unvisited_size_11053 = glam_size(unvisited, 1)
            __frontier_11020_est_11054 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            __frontier_11020_use_dense_11045 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__frontier_11020_alt_11040, __frontier_11020_use_dense_11045, _G_stored_11051, _G_stored_11052, _G_stored_11066, _G_stored_11067, _frontier_11020, _frontier_alt_11024, G, frontier, level, level_idx, unvisited, ) = kernel_2c4f28cd30d849a29ea3bde59468ae50(__frontier_alt_11024_stored_11048, _unvisited_stored_11049, __frontier_alt_11024_stored_11050, _G_stored_11051, _G_stored_11052, _unvisited_size_11053, ___frontier_11020_alt_11040_size_11046, ___frontier_11020_alt_11040_size_11047, __frontier_11020_alt_11040, _G_stored_11066, _G_stored_11067, _frontier_11020, _frontier_alt_11024, G, frontier, level, level_idx, unvisited, __frontier_11020_est_11054, __frontier_11020_use_dense_11045)
            ___frontier_11020_alt_11040_size_11046 = glam_release!(___frontier_11020_alt_11040_size_11046, glam_args)
            ___frontier_11020_alt_11040_size_11047 = glam_release!(___frontier_11020_alt_11040_size_11047, glam_args)
            __frontier_11020_est_11054 = glam_release!(__frontier_11020_est_11054, glam_args)
            __frontier_alt_11024_stored_11048 = glam_release!(__frontier_alt_11024_stored_11048, glam_args)
            __frontier_alt_11024_stored_11050 = glam_release!(__frontier_alt_11024_stored_11050, glam_args)
            _unvisited_size_11053 = glam_release!(_unvisited_size_11053, glam_args)
            _unvisited_stored_11049 = glam_release!(_unvisited_stored_11049, glam_args)
            if __frontier_11020_use_dense_11045[]
                ___frontier_11020_alt_11040_nnz_count_11044 = glam_release!(___frontier_11020_alt_11040_nnz_count_11044, glam_args)
                __frontier_11020_alt_11040 = glam_release!(__frontier_11020_alt_11040, glam_args)
                __frontier_11020_alt_11040 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_frontier_alt_11024, 0), finch_size(G, 1), ))
                ___frontier_11020_alt_11040_nnz_count_11044 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ____frontier_11020_alt_11040_nnz_count_11044_local_11358 = Finch.Scalar{0, Int64}(0)
                (__frontier_11020_alt_11040, _G_stored_11051, _G_stored_11052, _G_stored_11066, _G_stored_11067, _frontier_11020, _frontier_alt_11024, G, frontier, level, level_idx, unvisited, ___frontier_11020_alt_11040_nnz_count_11044, ) = kernel_bbb70b0105ad48718ff767132c618434(_frontier_alt_11024, G, unvisited, _G_stored_11051, _G_stored_11052, _G_stored_11066, _G_stored_11067, _frontier_11020, frontier, level, level_idx, __frontier_11020_alt_11040, ___frontier_11020_alt_11040_nnz_count_11044, ____frontier_11020_alt_11040_nnz_count_11044_local_11358, finch_size(_frontier_alt_11024, 0), finch_size(_frontier_alt_11024, 1), finch_size(G, 1))
                ____frontier_11020_alt_11040_nnz_count_11044_local_11358 = glam_release!(____frontier_11020_alt_11040_nnz_count_11044_local_11358, glam_args)
                __frontier_11020_use_dense_11045 = glam_release!(__frontier_11020_use_dense_11045, glam_args)
                ___frontier_11020_alt_11040_stored_11055 = glam_nnz(__frontier_11020_alt_11040, ___frontier_11020_alt_11040_nnz_count_11044, 0)
                ___frontier_11020_alt_11040_stored_11056 = glam_nnz(__frontier_11020_alt_11040, ___frontier_11020_alt_11040_nnz_count_11044, 1)
                ___frontier_11020_alt_11040_size_11057 = glam_size(__frontier_11020_alt_11040, 0)
                ___frontier_11020_alt_11040_size_11058 = glam_size(__frontier_11020_alt_11040, 1)
                __frontier_11020_use_dense_11045 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __frontier_11020_to_sparse_11059 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_11020_alt_11040, __frontier_11020_to_sparse_11059, __frontier_11020_use_dense_11045, _G_stored_11051, _G_stored_11052, _G_stored_11066, _G_stored_11067, _frontier_11020, _frontier_alt_11024, G, frontier, level, level_idx, unvisited, ) = kernel_b649e0ee26134253ba2871b9508bb947(___frontier_11020_alt_11040_stored_11055, ___frontier_11020_alt_11040_stored_11056, ___frontier_11020_alt_11040_size_11057, ___frontier_11020_alt_11040_size_11058, __frontier_11020_alt_11040, _G_stored_11051, _G_stored_11052, _G_stored_11066, _G_stored_11067, _frontier_11020, _frontier_alt_11024, G, frontier, level, level_idx, unvisited, __frontier_11020_use_dense_11045, __frontier_11020_to_sparse_11059)
                ___frontier_11020_alt_11040_size_11057 = glam_release!(___frontier_11020_alt_11040_size_11057, glam_args)
                ___frontier_11020_alt_11040_size_11058 = glam_release!(___frontier_11020_alt_11040_size_11058, glam_args)
                ___frontier_11020_alt_11040_stored_11055 = glam_release!(___frontier_11020_alt_11040_stored_11055, glam_args)
                ___frontier_11020_alt_11040_stored_11056 = glam_release!(___frontier_11020_alt_11040_stored_11056, glam_args)
                if __frontier_11020_to_sparse_11059[]
                    __frontier_11020_to_sparse_11059 = glam_release!(__frontier_11020_to_sparse_11059, glam_args)
                    _frontier_11020 = glam_release!(_frontier_11020, glam_args)
                    _frontier_11020 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_11020_alt_11040, 0), finch_size(__frontier_11020_alt_11040, 1), ))
                    (__frontier_11020_alt_11040, __frontier_11020_use_dense_11045, _G_stored_11051, _G_stored_11052, _G_stored_11066, _G_stored_11067, _frontier_11020, _frontier_alt_11024, G, frontier, level, level_idx, unvisited, ) = kernel_8ba10096088443ceb4879de71a2d1122(__frontier_11020_alt_11040, __frontier_11020_use_dense_11045, _G_stored_11051, _G_stored_11052, _G_stored_11066, _G_stored_11067, _frontier_alt_11024, G, frontier, level, level_idx, unvisited, _frontier_11020, finch_size(__frontier_11020_alt_11040, 0), finch_size(__frontier_11020_alt_11040, 1))
                else
                    __frontier_11020_to_sparse_11059 = glam_release!(__frontier_11020_to_sparse_11059, glam_args)
                end
            else
                _frontier_11020 = glam_release!(_frontier_11020, glam_args)
                _frontier_11020 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_alt_11024, 0), finch_size(G, 1), ))
                (__frontier_11020_alt_11040, __frontier_11020_use_dense_11045, _G_stored_11051, _G_stored_11052, _G_stored_11066, _G_stored_11067, _frontier_11020, _frontier_alt_11024, G, frontier, level, level_idx, unvisited, ) = kernel_c1d12311c5c14bbe96087f0f7d949f4e(_frontier_alt_11024, G, unvisited, __frontier_11020_alt_11040, __frontier_11020_use_dense_11045, _G_stored_11051, _G_stored_11052, _G_stored_11066, _G_stored_11067, frontier, level, level_idx, _frontier_11020, finch_size(_frontier_alt_11024, 0), finch_size(_frontier_alt_11024, 1), finch_size(G, 1))
            end
            __frontier_11020_in_dense_11043 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__frontier_11020_alt_11040, __frontier_11020_in_dense_11043, _G_stored_11051, _G_stored_11052, _G_stored_11066, _G_stored_11067, _frontier_11020, _frontier_alt_11024, G, frontier, level, level_idx, unvisited, ) = kernel_0c6ef7f152be436682b2d62a0c25031b(__frontier_11020_use_dense_11045, __frontier_11020_alt_11040, _G_stored_11051, _G_stored_11052, _G_stored_11066, _G_stored_11067, _frontier_11020, _frontier_alt_11024, G, frontier, level, level_idx, unvisited, __frontier_11020_in_dense_11043)
            __frontier_11020_use_dense_11045 = glam_release!(__frontier_11020_use_dense_11045, glam_args)
        else
            _frontier_in_dense_11027 = glam_release!(_frontier_in_dense_11027, glam_args)
            _level_idx_local_11256 = Finch.Scalar{0, Int64}(0)
            (__frontier_11020_alt_11040, _G_stored_11051, _G_stored_11052, _G_stored_11066, _G_stored_11067, _frontier_11020, _frontier_alt_11024, G, frontier, level, level_idx, unvisited, ) = kernel_5e589190f4494031a19f148d40c9ab32(level, frontier, level_idx, unvisited, __frontier_11020_alt_11040, _G_stored_11051, _G_stored_11052, _G_stored_11066, _G_stored_11067, _frontier_11020, _frontier_alt_11024, G, _level_idx_local_11256, finch_size(level, 0), finch_size(level, 1))
            _level_idx_local_11256 = glam_release!(_level_idx_local_11256, glam_args)
            ___frontier_11020_alt_11040_size_11061 = glam_size(__frontier_11020_alt_11040, 0)
            ___frontier_11020_alt_11040_size_11062 = glam_size(__frontier_11020_alt_11040, 1)
            _frontier_stored_11063 = glam_dimension_size(frontier, 0)
            _unvisited_stored_11064 = glam_dimension_size(unvisited, 0)
            _frontier_stored_11065 = glam_dimension_size(frontier, 1)
            _unvisited_size_11068 = glam_size(unvisited, 1)
            __frontier_11020_est_11069 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            __frontier_11020_use_dense_11060 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__frontier_11020_alt_11040, __frontier_11020_use_dense_11060, _G_stored_11051, _G_stored_11052, _G_stored_11066, _G_stored_11067, _frontier_11020, _frontier_alt_11024, G, frontier, level, level_idx, unvisited, ) = kernel_2d42bc855cf141eba62b749273b0cd06(_frontier_stored_11063, _unvisited_stored_11064, _frontier_stored_11065, _G_stored_11066, _G_stored_11067, _unvisited_size_11068, ___frontier_11020_alt_11040_size_11061, ___frontier_11020_alt_11040_size_11062, __frontier_11020_alt_11040, _G_stored_11051, _G_stored_11052, _frontier_11020, _frontier_alt_11024, G, frontier, level, level_idx, unvisited, __frontier_11020_est_11069, __frontier_11020_use_dense_11060)
            ___frontier_11020_alt_11040_size_11061 = glam_release!(___frontier_11020_alt_11040_size_11061, glam_args)
            ___frontier_11020_alt_11040_size_11062 = glam_release!(___frontier_11020_alt_11040_size_11062, glam_args)
            __frontier_11020_est_11069 = glam_release!(__frontier_11020_est_11069, glam_args)
            _frontier_stored_11063 = glam_release!(_frontier_stored_11063, glam_args)
            _frontier_stored_11065 = glam_release!(_frontier_stored_11065, glam_args)
            _unvisited_size_11068 = glam_release!(_unvisited_size_11068, glam_args)
            _unvisited_stored_11064 = glam_release!(_unvisited_stored_11064, glam_args)
            if __frontier_11020_use_dense_11060[]
                ___frontier_11020_alt_11040_nnz_count_11044 = glam_release!(___frontier_11020_alt_11040_nnz_count_11044, glam_args)
                __frontier_11020_alt_11040 = glam_release!(__frontier_11020_alt_11040, glam_args)
                __frontier_11020_alt_11040 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(frontier, 0), finch_size(G, 1), ))
                ___frontier_11020_alt_11040_nnz_count_11044 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ____frontier_11020_alt_11040_nnz_count_11044_local_11637 = Finch.Scalar{0, Int64}(0)
                (__frontier_11020_alt_11040, _G_stored_11051, _G_stored_11052, _G_stored_11066, _G_stored_11067, _frontier_11020, _frontier_alt_11024, G, frontier, level, level_idx, unvisited, ___frontier_11020_alt_11040_nnz_count_11044, ) = kernel_d1f24c5c52cb403c8b199f3cded3d660(frontier, G, unvisited, _G_stored_11051, _G_stored_11052, _G_stored_11066, _G_stored_11067, _frontier_11020, _frontier_alt_11024, level, level_idx, __frontier_11020_alt_11040, ___frontier_11020_alt_11040_nnz_count_11044, ____frontier_11020_alt_11040_nnz_count_11044_local_11637, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                ____frontier_11020_alt_11040_nnz_count_11044_local_11637 = glam_release!(____frontier_11020_alt_11040_nnz_count_11044_local_11637, glam_args)
                __frontier_11020_use_dense_11060 = glam_release!(__frontier_11020_use_dense_11060, glam_args)
                ___frontier_11020_alt_11040_stored_11070 = glam_nnz(__frontier_11020_alt_11040, ___frontier_11020_alt_11040_nnz_count_11044, 0)
                ___frontier_11020_alt_11040_stored_11071 = glam_nnz(__frontier_11020_alt_11040, ___frontier_11020_alt_11040_nnz_count_11044, 1)
                ___frontier_11020_alt_11040_size_11072 = glam_size(__frontier_11020_alt_11040, 0)
                ___frontier_11020_alt_11040_size_11073 = glam_size(__frontier_11020_alt_11040, 1)
                __frontier_11020_use_dense_11060 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __frontier_11020_to_sparse_11074 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_11020_alt_11040, __frontier_11020_to_sparse_11074, __frontier_11020_use_dense_11060, _G_stored_11051, _G_stored_11052, _G_stored_11066, _G_stored_11067, _frontier_11020, _frontier_alt_11024, G, frontier, level, level_idx, unvisited, ) = kernel_b649e0ee26134253ba2871b9508bb947(___frontier_11020_alt_11040_stored_11070, ___frontier_11020_alt_11040_stored_11071, ___frontier_11020_alt_11040_size_11072, ___frontier_11020_alt_11040_size_11073, __frontier_11020_alt_11040, _G_stored_11051, _G_stored_11052, _G_stored_11066, _G_stored_11067, _frontier_11020, _frontier_alt_11024, G, frontier, level, level_idx, unvisited, __frontier_11020_use_dense_11060, __frontier_11020_to_sparse_11074)
                ___frontier_11020_alt_11040_size_11072 = glam_release!(___frontier_11020_alt_11040_size_11072, glam_args)
                ___frontier_11020_alt_11040_size_11073 = glam_release!(___frontier_11020_alt_11040_size_11073, glam_args)
                ___frontier_11020_alt_11040_stored_11070 = glam_release!(___frontier_11020_alt_11040_stored_11070, glam_args)
                ___frontier_11020_alt_11040_stored_11071 = glam_release!(___frontier_11020_alt_11040_stored_11071, glam_args)
                if __frontier_11020_to_sparse_11074[]
                    __frontier_11020_to_sparse_11074 = glam_release!(__frontier_11020_to_sparse_11074, glam_args)
                    _frontier_11020 = glam_release!(_frontier_11020, glam_args)
                    _frontier_11020 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_11020_alt_11040, 0), finch_size(__frontier_11020_alt_11040, 1), ))
                    (__frontier_11020_alt_11040, __frontier_11020_use_dense_11060, _G_stored_11051, _G_stored_11052, _G_stored_11066, _G_stored_11067, _frontier_11020, _frontier_alt_11024, G, frontier, level, level_idx, unvisited, ) = kernel_8ba10096088443ceb4879de71a2d1122(__frontier_11020_alt_11040, __frontier_11020_use_dense_11060, _G_stored_11051, _G_stored_11052, _G_stored_11066, _G_stored_11067, _frontier_alt_11024, G, frontier, level, level_idx, unvisited, _frontier_11020, finch_size(__frontier_11020_alt_11040, 0), finch_size(__frontier_11020_alt_11040, 1))
                else
                    __frontier_11020_to_sparse_11074 = glam_release!(__frontier_11020_to_sparse_11074, glam_args)
                end
            else
                _frontier_11020 = glam_release!(_frontier_11020, glam_args)
                _frontier_11020 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(frontier, 0), finch_size(G, 1), ))
                (__frontier_11020_alt_11040, __frontier_11020_use_dense_11060, _G_stored_11051, _G_stored_11052, _G_stored_11066, _G_stored_11067, _frontier_11020, _frontier_alt_11024, G, frontier, level, level_idx, unvisited, ) = kernel_52394ad3ba9a4c48964fec0f0ba89d7a(frontier, G, unvisited, __frontier_11020_alt_11040, __frontier_11020_use_dense_11060, _G_stored_11051, _G_stored_11052, _G_stored_11066, _G_stored_11067, _frontier_alt_11024, level, level_idx, _frontier_11020, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
            end
            __frontier_11020_in_dense_11043 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__frontier_11020_alt_11040, __frontier_11020_in_dense_11043, _G_stored_11051, _G_stored_11052, _G_stored_11066, _G_stored_11067, _frontier_11020, _frontier_alt_11024, G, frontier, level, level_idx, unvisited, ) = kernel_0c6ef7f152be436682b2d62a0c25031b(__frontier_11020_use_dense_11060, __frontier_11020_alt_11040, _G_stored_11051, _G_stored_11052, _G_stored_11066, _G_stored_11067, _frontier_11020, _frontier_alt_11024, G, frontier, level, level_idx, unvisited, __frontier_11020_in_dense_11043)
            __frontier_11020_use_dense_11060 = glam_release!(__frontier_11020_use_dense_11060, glam_args)
        end
        __frontier_alt_11024_size_11030 = glam_size(_frontier_alt_11024, 0)
        __frontier_alt_11024_size_11031 = glam_size(_frontier_alt_11024, 1)
        if __frontier_11020_in_dense_11043[]
            __frontier_11020_stored_11032 = glam_nnz(__frontier_11020_alt_11040, ___frontier_11020_alt_11040_nnz_count_11044, 0)
            __frontier_11020_stored_11033 = glam_nnz(__frontier_11020_alt_11040, ___frontier_11020_alt_11040_nnz_count_11044, 1)
            _frontier_est_11034 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _frontier_use_dense_11029 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__frontier_11020_alt_11040, __frontier_11020_in_dense_11043, _G_stored_11051, _G_stored_11052, _G_stored_11066, _G_stored_11067, _frontier_11020, _frontier_alt_11024, _frontier_use_dense_11029, G, frontier, level, level_idx, unvisited, ) = kernel_e072d7aeb18c481abb5bbb891f46e54f(__frontier_11020_stored_11032, __frontier_11020_stored_11033, __frontier_alt_11024_size_11030, __frontier_alt_11024_size_11031, __frontier_11020_alt_11040, __frontier_11020_in_dense_11043, _G_stored_11051, _G_stored_11052, _G_stored_11066, _G_stored_11067, _frontier_11020, _frontier_alt_11024, G, frontier, level, level_idx, unvisited, _frontier_est_11034, _frontier_use_dense_11029)
            __frontier_11020_stored_11032 = glam_release!(__frontier_11020_stored_11032, glam_args)
            __frontier_11020_stored_11033 = glam_release!(__frontier_11020_stored_11033, glam_args)
            __frontier_alt_11024_size_11030 = glam_release!(__frontier_alt_11024_size_11030, glam_args)
            __frontier_alt_11024_size_11031 = glam_release!(__frontier_alt_11024_size_11031, glam_args)
            _frontier_est_11034 = glam_release!(_frontier_est_11034, glam_args)
            if _frontier_use_dense_11029[]
                __frontier_alt_11024_nnz_count_11028 = glam_release!(__frontier_alt_11024_nnz_count_11028, glam_args)
                _frontier_alt_11024 = glam_release!(_frontier_alt_11024, glam_args)
                _frontier_alt_11024 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(__frontier_11020_alt_11040, 0), finch_size(__frontier_11020_alt_11040, 1), ))
                __frontier_alt_11024_nnz_count_11028 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___frontier_alt_11024_nnz_count_11028_local_11957 = Finch.Scalar{0, Int64}(0)
                (__frontier_11020_alt_11040, __frontier_11020_in_dense_11043, _G_stored_11051, _G_stored_11052, _G_stored_11066, _G_stored_11067, _frontier_11020, _frontier_alt_11024, G, frontier, level, level_idx, unvisited, __frontier_alt_11024_nnz_count_11028, ) = kernel_54d1d820b41b4dbcbac15f3db843cd66(__frontier_11020_alt_11040, __frontier_11020_in_dense_11043, _G_stored_11051, _G_stored_11052, _G_stored_11066, _G_stored_11067, _frontier_11020, G, frontier, level, level_idx, unvisited, _frontier_alt_11024, __frontier_alt_11024_nnz_count_11028, ___frontier_alt_11024_nnz_count_11028_local_11957, finch_size(__frontier_11020_alt_11040, 0), finch_size(__frontier_11020_alt_11040, 1))
                ___frontier_alt_11024_nnz_count_11028_local_11957 = glam_release!(___frontier_alt_11024_nnz_count_11028_local_11957, glam_args)
                _frontier_use_dense_11029 = glam_release!(_frontier_use_dense_11029, glam_args)
                __frontier_alt_11024_stored_11035 = glam_nnz(_frontier_alt_11024, __frontier_alt_11024_nnz_count_11028, 0)
                __frontier_alt_11024_stored_11036 = glam_nnz(_frontier_alt_11024, __frontier_alt_11024_nnz_count_11028, 1)
                __frontier_alt_11024_size_11037 = glam_size(_frontier_alt_11024, 0)
                __frontier_alt_11024_size_11038 = glam_size(_frontier_alt_11024, 1)
                _frontier_use_dense_11029 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _frontier_to_sparse_11039 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_11020_alt_11040, __frontier_11020_in_dense_11043, _G_stored_11051, _G_stored_11052, _G_stored_11066, _G_stored_11067, _frontier_11020, _frontier_alt_11024, _frontier_to_sparse_11039, _frontier_use_dense_11029, G, frontier, level, level_idx, unvisited, ) = kernel_6c098a7945094e3db83bedf827c599fa(__frontier_alt_11024_stored_11035, __frontier_alt_11024_stored_11036, __frontier_alt_11024_size_11037, __frontier_alt_11024_size_11038, __frontier_11020_alt_11040, __frontier_11020_in_dense_11043, _G_stored_11051, _G_stored_11052, _G_stored_11066, _G_stored_11067, _frontier_11020, _frontier_alt_11024, G, frontier, level, level_idx, unvisited, _frontier_use_dense_11029, _frontier_to_sparse_11039)
                __frontier_alt_11024_size_11037 = glam_release!(__frontier_alt_11024_size_11037, glam_args)
                __frontier_alt_11024_size_11038 = glam_release!(__frontier_alt_11024_size_11038, glam_args)
                __frontier_alt_11024_stored_11035 = glam_release!(__frontier_alt_11024_stored_11035, glam_args)
                __frontier_alt_11024_stored_11036 = glam_release!(__frontier_alt_11024_stored_11036, glam_args)
                if _frontier_to_sparse_11039[]
                    _frontier_to_sparse_11039 = glam_release!(_frontier_to_sparse_11039, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_11020_alt_11040, 0), finch_size(__frontier_11020_alt_11040, 1), ))
                    (__frontier_11020_alt_11040, __frontier_11020_in_dense_11043, _G_stored_11051, _G_stored_11052, _G_stored_11066, _G_stored_11067, _frontier_11020, _frontier_alt_11024, _frontier_use_dense_11029, G, frontier, level, level_idx, unvisited, ) = kernel_47e49f56d66b44a0b6e8ea3bfc11eec4(__frontier_11020_alt_11040, __frontier_11020_in_dense_11043, _G_stored_11051, _G_stored_11052, _G_stored_11066, _G_stored_11067, _frontier_11020, _frontier_alt_11024, _frontier_use_dense_11029, G, level, level_idx, unvisited, frontier, finch_size(__frontier_11020_alt_11040, 0), finch_size(__frontier_11020_alt_11040, 1))
                else
                    _frontier_to_sparse_11039 = glam_release!(_frontier_to_sparse_11039, glam_args)
                end
            else
                frontier = glam_release!(frontier, glam_args)
                frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_11020_alt_11040, 0), finch_size(__frontier_11020_alt_11040, 1), ))
                (__frontier_11020_alt_11040, __frontier_11020_in_dense_11043, _G_stored_11051, _G_stored_11052, _G_stored_11066, _G_stored_11067, _frontier_11020, _frontier_alt_11024, _frontier_use_dense_11029, G, frontier, level, level_idx, unvisited, ) = kernel_47e49f56d66b44a0b6e8ea3bfc11eec4(__frontier_11020_alt_11040, __frontier_11020_in_dense_11043, _G_stored_11051, _G_stored_11052, _G_stored_11066, _G_stored_11067, _frontier_11020, _frontier_alt_11024, _frontier_use_dense_11029, G, level, level_idx, unvisited, frontier, finch_size(__frontier_11020_alt_11040, 0), finch_size(__frontier_11020_alt_11040, 1))
            end
        else
            __frontier_11020_stored_11032 = glam_dimension_size(_frontier_11020, 0)
            __frontier_11020_stored_11033 = glam_dimension_size(_frontier_11020, 1)
            _frontier_est_11034 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _frontier_use_dense_11029 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__frontier_11020_alt_11040, __frontier_11020_in_dense_11043, _G_stored_11051, _G_stored_11052, _G_stored_11066, _G_stored_11067, _frontier_11020, _frontier_alt_11024, _frontier_use_dense_11029, G, frontier, level, level_idx, unvisited, ) = kernel_e072d7aeb18c481abb5bbb891f46e54f(__frontier_11020_stored_11032, __frontier_11020_stored_11033, __frontier_alt_11024_size_11030, __frontier_alt_11024_size_11031, __frontier_11020_alt_11040, __frontier_11020_in_dense_11043, _G_stored_11051, _G_stored_11052, _G_stored_11066, _G_stored_11067, _frontier_11020, _frontier_alt_11024, G, frontier, level, level_idx, unvisited, _frontier_est_11034, _frontier_use_dense_11029)
            __frontier_11020_stored_11032 = glam_release!(__frontier_11020_stored_11032, glam_args)
            __frontier_11020_stored_11033 = glam_release!(__frontier_11020_stored_11033, glam_args)
            __frontier_alt_11024_size_11030 = glam_release!(__frontier_alt_11024_size_11030, glam_args)
            __frontier_alt_11024_size_11031 = glam_release!(__frontier_alt_11024_size_11031, glam_args)
            _frontier_est_11034 = glam_release!(_frontier_est_11034, glam_args)
            if _frontier_use_dense_11029[]
                __frontier_alt_11024_nnz_count_11028 = glam_release!(__frontier_alt_11024_nnz_count_11028, glam_args)
                _frontier_alt_11024 = glam_release!(_frontier_alt_11024, glam_args)
                _frontier_alt_11024 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_frontier_11020, 0), finch_size(_frontier_11020, 1), ))
                __frontier_alt_11024_nnz_count_11028 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___frontier_alt_11024_nnz_count_11028_local_12196 = Finch.Scalar{0, Int64}(0)
                (__frontier_11020_alt_11040, __frontier_11020_in_dense_11043, _G_stored_11051, _G_stored_11052, _G_stored_11066, _G_stored_11067, _frontier_11020, _frontier_alt_11024, G, frontier, level, level_idx, unvisited, __frontier_alt_11024_nnz_count_11028, ) = kernel_aba91e1d317c4ddbb8d7c97d6098ad8a(_frontier_11020, __frontier_11020_alt_11040, __frontier_11020_in_dense_11043, _G_stored_11051, _G_stored_11052, _G_stored_11066, _G_stored_11067, G, frontier, level, level_idx, unvisited, _frontier_alt_11024, __frontier_alt_11024_nnz_count_11028, ___frontier_alt_11024_nnz_count_11028_local_12196, finch_size(_frontier_11020, 0), finch_size(_frontier_11020, 1))
                ___frontier_alt_11024_nnz_count_11028_local_12196 = glam_release!(___frontier_alt_11024_nnz_count_11028_local_12196, glam_args)
                _frontier_use_dense_11029 = glam_release!(_frontier_use_dense_11029, glam_args)
                __frontier_alt_11024_stored_11035 = glam_nnz(_frontier_alt_11024, __frontier_alt_11024_nnz_count_11028, 0)
                __frontier_alt_11024_stored_11036 = glam_nnz(_frontier_alt_11024, __frontier_alt_11024_nnz_count_11028, 1)
                __frontier_alt_11024_size_11037 = glam_size(_frontier_alt_11024, 0)
                __frontier_alt_11024_size_11038 = glam_size(_frontier_alt_11024, 1)
                _frontier_use_dense_11029 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _frontier_to_sparse_11039 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_11020_alt_11040, __frontier_11020_in_dense_11043, _G_stored_11051, _G_stored_11052, _G_stored_11066, _G_stored_11067, _frontier_11020, _frontier_alt_11024, _frontier_to_sparse_11039, _frontier_use_dense_11029, G, frontier, level, level_idx, unvisited, ) = kernel_6c098a7945094e3db83bedf827c599fa(__frontier_alt_11024_stored_11035, __frontier_alt_11024_stored_11036, __frontier_alt_11024_size_11037, __frontier_alt_11024_size_11038, __frontier_11020_alt_11040, __frontier_11020_in_dense_11043, _G_stored_11051, _G_stored_11052, _G_stored_11066, _G_stored_11067, _frontier_11020, _frontier_alt_11024, G, frontier, level, level_idx, unvisited, _frontier_use_dense_11029, _frontier_to_sparse_11039)
                __frontier_alt_11024_size_11037 = glam_release!(__frontier_alt_11024_size_11037, glam_args)
                __frontier_alt_11024_size_11038 = glam_release!(__frontier_alt_11024_size_11038, glam_args)
                __frontier_alt_11024_stored_11035 = glam_release!(__frontier_alt_11024_stored_11035, glam_args)
                __frontier_alt_11024_stored_11036 = glam_release!(__frontier_alt_11024_stored_11036, glam_args)
                if _frontier_to_sparse_11039[]
                    _frontier_to_sparse_11039 = glam_release!(_frontier_to_sparse_11039, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_alt_11024, 0), finch_size(_frontier_alt_11024, 1), ))
                    (__frontier_11020_alt_11040, __frontier_11020_in_dense_11043, _G_stored_11051, _G_stored_11052, _G_stored_11066, _G_stored_11067, _frontier_11020, _frontier_alt_11024, _frontier_use_dense_11029, G, frontier, level, level_idx, unvisited, ) = kernel_60db45cd286a4e82ad9c09f14529cad8(_frontier_alt_11024, __frontier_11020_alt_11040, __frontier_11020_in_dense_11043, _G_stored_11051, _G_stored_11052, _G_stored_11066, _G_stored_11067, _frontier_11020, _frontier_use_dense_11029, G, level, level_idx, unvisited, frontier, finch_size(_frontier_alt_11024, 0), finch_size(_frontier_alt_11024, 1))
                else
                    _frontier_to_sparse_11039 = glam_release!(_frontier_to_sparse_11039, glam_args)
                end
            else
                frontier = glam_release!(frontier, glam_args)
                frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_11020, 0), finch_size(_frontier_11020, 1), ))
                (__frontier_11020_alt_11040, __frontier_11020_in_dense_11043, _G_stored_11051, _G_stored_11052, _G_stored_11066, _G_stored_11067, _frontier_11020, _frontier_alt_11024, _frontier_use_dense_11029, G, frontier, level, level_idx, unvisited, ) = kernel_27a2e9ae29554985baf01f4ebd68abaf(_frontier_11020, __frontier_11020_alt_11040, __frontier_11020_in_dense_11043, _G_stored_11051, _G_stored_11052, _G_stored_11066, _G_stored_11067, _frontier_alt_11024, _frontier_use_dense_11029, G, level, level_idx, unvisited, frontier, finch_size(_frontier_11020, 0), finch_size(_frontier_11020, 1))
            end
        end
        _frontier_in_dense_11027 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (__frontier_11020_alt_11040, __frontier_11020_in_dense_11043, _G_stored_11051, _G_stored_11052, _G_stored_11066, _G_stored_11067, _frontier_11020, _frontier_alt_11024, _frontier_in_dense_11027, _frontier_use_dense_11029, G, frontier, level, level_idx, unvisited, ) = kernel_dc85d82a6cb94e968ede91fc44f80975(_frontier_use_dense_11029, level_idx, __frontier_11020_alt_11040, __frontier_11020_in_dense_11043, _G_stored_11051, _G_stored_11052, _G_stored_11066, _G_stored_11067, _frontier_11020, _frontier_alt_11024, G, frontier, level, unvisited, _frontier_in_dense_11027)
        if _frontier_use_dense_11029[]
            _frontier_use_dense_11029 = glam_release!(_frontier_use_dense_11029, glam_args)
            nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _nonempty_local_12385 = Finch.Scalar{false, Bool}(false)
            (__frontier_11020_alt_11040, __frontier_11020_in_dense_11043, _G_stored_11051, _G_stored_11052, _G_stored_11066, _G_stored_11067, _frontier_11020, _frontier_alt_11024, _frontier_in_dense_11027, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_15911936420847b791a8a48699e24708(_frontier_alt_11024, __frontier_11020_alt_11040, __frontier_11020_in_dense_11043, _G_stored_11051, _G_stored_11052, _G_stored_11066, _G_stored_11067, _frontier_11020, _frontier_in_dense_11027, G, frontier, level, level_idx, unvisited, nonempty, _nonempty_local_12385, finch_size(_frontier_alt_11024, 0), finch_size(_frontier_alt_11024, 1))
            _nonempty_local_12385 = glam_release!(_nonempty_local_12385, glam_args)
        else
            _frontier_use_dense_11029 = glam_release!(_frontier_use_dense_11029, glam_args)
            nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _nonempty_local_12434 = Finch.Scalar{false, Bool}(false)
            (__frontier_11020_alt_11040, __frontier_11020_in_dense_11043, _G_stored_11051, _G_stored_11052, _G_stored_11066, _G_stored_11067, _frontier_11020, _frontier_alt_11024, _frontier_in_dense_11027, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_88fbc2c80770471c843772c7d791c8ef(frontier, __frontier_11020_alt_11040, __frontier_11020_in_dense_11043, _G_stored_11051, _G_stored_11052, _G_stored_11066, _G_stored_11067, _frontier_11020, _frontier_alt_11024, _frontier_in_dense_11027, G, level, level_idx, unvisited, nonempty, _nonempty_local_12434, finch_size(frontier, 0), finch_size(frontier, 1))
            _nonempty_local_12434 = glam_release!(_nonempty_local_12434, glam_args)
        end
    end
    nonempty = glam_release!(nonempty, glam_args)
    ___frontier_11020_alt_11040_nnz_count_11044 = glam_release!(___frontier_11020_alt_11040_nnz_count_11044, glam_args)
    __frontier_11020_alt_11040 = glam_release!(__frontier_11020_alt_11040, glam_args)
    __frontier_alt_11024_nnz_count_11028 = glam_release!(__frontier_alt_11024_nnz_count_11028, glam_args)
    _G_stored_11051 = glam_release!(_G_stored_11051, glam_args)
    _G_stored_11052 = glam_release!(_G_stored_11052, glam_args)
    _G_stored_11066 = glam_release!(_G_stored_11066, glam_args)
    _G_stored_11067 = glam_release!(_G_stored_11067, glam_args)
    _frontier_11020 = glam_release!(_frontier_11020, glam_args)
    _frontier_alt_11024 = glam_release!(_frontier_alt_11024, glam_args)
    frontier = glam_release!(frontier, glam_args)
    level_idx = glam_release!(level_idx, glam_args)
    unvisited = glam_release!(unvisited, glam_args)
    if _frontier_in_dense_11027[]
        _frontier_in_dense_11027 = glam_release!(_frontier_in_dense_11027, glam_args)
    else
        _frontier_in_dense_11027 = glam_release!(_frontier_in_dense_11027, glam_args)
    end
    if __frontier_11020_in_dense_11043[]
        __frontier_11020_in_dense_11043 = glam_release!(__frontier_11020_in_dense_11043, glam_args)
    else
        __frontier_11020_in_dense_11043 = glam_release!(__frontier_11020_in_dense_11043, glam_args)
    end
    return (level, )
end

function glam_call(sources, perms, targets, args...)
    empty!(GLAM_TRANSPOSES)
    empty!(GLAM_PROVIDED)
    glam_register_transposes!(sources, perms, targets)
    results = multi_source_bfs(args...)
    empty!(GLAM_TRANSPOSES)
    empty!(GLAM_PROVIDED)
    return results
end

end
