module Glam_bfs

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
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), source :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_nnz_count#17 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_nnz_count#17_local#116 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: G, frontier, level, level_idx, nonempty, unvisited, #unvisited_nnz_count#17
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v1 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v8 = Finch.Scalar{0, Int64}(0)
        v10 = 1
    Finch.@finch_kernel function kernel_539de6f12ac847b89aba7af0cd84474d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v10)
        if !isequal(true,false)
            v0[identity(v1[] + 1)] <<Finch.initwrite(false)>>= true
        end
        v8 .= 0
        for v14 = 1:v10
            v2[v14] := true
            v8[] += !isequal(true,false)
        end
        v5[] := 1
        v6[] := true
        v7 .= 0
        v7[] := v8[]
        return v3,v0,v4,v5,v6,v2,v7
    end
end)

# block kernel 1
# arguments: #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#5 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier#0, #frontier_alt#3, #frontier_in_dense#5, G, frontier, level, level_idx, nonempty, unvisited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
    Finch.@finch_kernel function kernel_a5c038af8eb1445eb10a93fc260a1449(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v8[] := false
        return v0,v1,v8,v2,v3,v4,v5,v6,v7
    end
end)

# block kernel 2
# arguments: #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#5 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier#0, #frontier_alt#3, #frontier_in_dense#5, #unvisited_alt#14, #unvisited_in_dense#16, G, frontier, level, level_idx, nonempty, unvisited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
    Finch.@finch_kernel function kernel_29ceab3c981e4ca1b25513dd4a4995a6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10[] := true
        return v0,v1,v2,v3,v10,v4,v5,v6,v7,v8,v9
    end
end)

# block kernel 3
# arguments: ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#5 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#52 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#50, ##frontier#0_in_dense#52, #frontier#0, #frontier_alt#3, #frontier_in_dense#5, #unvisited_alt#14, #unvisited_in_dense#16, G, frontier, level, level_idx, nonempty, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v5 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
    Finch.@finch_kernel function kernel_3d0a4ff0c00b4649b96ec2947d4fc3b1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12[] := false
        return v0,v12,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 4
# arguments: level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#57 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#67 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#77 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#87 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #level_idx_local#255 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##frontier#0_alt#50, #G_stored#57, #G_stored#58, #G_stored#67, #G_stored#68, #G_stored#77, #G_stored#78, #G_stored#87, #G_stored#88, #frontier#0, #frontier_alt#3, #unvisited_alt#14, #unvisited_in_dense#16, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v14 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v18 = Finch.Scalar{0, Int64}(0)
        v19 = 1
    Finch.@finch_kernel function kernel_20e294fec5d2436b8a5a5d3a281b3c39(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v18 .= 0
        v18[] := v2[]
        for v28 = 1:v19
            v0[v28] |= (v1[v28] * v18[])
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v1,v13,v14,v15,v16,v0,v2,v17
    end
end)

# block kernel 5
# arguments: #unvisited_stored#21 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#3_size#20 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#19 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#57 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#67 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#77 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#87 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_est#22 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#18 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#50, #G_stored#57, #G_stored#58, #G_stored#67, #G_stored#68, #G_stored#77, #G_stored#78, #G_stored#87, #G_stored#88, #frontier#0, #frontier_alt#3, #unvisited_alt#14, #unvisited_use_dense#18, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v21 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
    Finch.@finch_kernel function kernel_71898a62973b4d6d94f6fb25890ae702(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v20[] := min(min(v0[],max(v1[],1)),v2[])
        v21[] := (v20[] > (0.04 * v2[]))
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v21,v15,v16,v17,v18,v19
    end
end)

# block kernel 6
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#57 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#67 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#77 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#87 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_nnz_count#17 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_nnz_delta#407 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_nnz_delta#407_local#457 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##frontier#0_alt#50, #G_stored#57, #G_stored#58, #G_stored#67, #G_stored#68, #G_stored#77, #G_stored#78, #G_stored#87, #G_stored#88, #frontier#0, #frontier_alt#3, #unvisited_alt#14, G, frontier, level, level_idx, unvisited, #unvisited_nnz_count#17
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v17 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v18 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v19 = Finch.Scalar{0, Int64}(0)
        v20 = 1
    Finch.@finch_kernel function kernel_a75a9db794e245488a51ab3476953282(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v19 .= 0
        for v29 = 1:v20
            v19[] += Finch.logical_and(v0[v29],v1[v29])
        end
        v17[] += -(v19[])
        for v30 = 1:v20
            v0[v30] <<Finch.logical_and>>= iszero(v1[v30])
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v1,v12,v13,v14,v15,v16,v0,v17
    end
end)

# block kernel 7
# arguments: #unvisited_stored#23 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#24 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#57 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#67 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#77 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#87 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#18 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#25 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#50, #G_stored#57, #G_stored#58, #G_stored#67, #G_stored#68, #G_stored#77, #G_stored#78, #G_stored#87, #G_stored#88, #frontier#0, #frontier_alt#3, #unvisited_alt#14, #unvisited_to_sparse#25, #unvisited_use_dense#18, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v20 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
    Finch.@finch_kernel function kernel_516d0a4f8e4e4a8a87178cd6a4cd21f5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v19[] := (v0[] > (0.04 * v1[]))
        v20 .= false
        v20[] <<Finch.initwrite(false)>>= iszero(v19[])
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v20,v19,v14,v15,v16,v17,v18
    end
end)

# block kernel 8
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#57 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#67 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#77 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#87 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#18 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#50, #G_stored#57, #G_stored#58, #G_stored#67, #G_stored#68, #G_stored#77, #G_stored#78, #G_stored#87, #G_stored#88, #frontier#0, #frontier_alt#3, #unvisited_alt#14, #unvisited_use_dense#18, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v18 = 1
    Finch.@finch_kernel function kernel_787944c211a948be9bb4d55a44ca7a8c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17 .= false
        for v27 = 1:v18
            let v28 = v0[v27]
                if !isequal(v28,false)
                    v17[v27] <<Finch.initwrite(false)>>= v28
                end
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v17,v12,v13,v14,v15,v16,v0
    end
end)

# block kernel 9
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#57 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#67 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#77 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#87 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#18 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#50, #G_stored#57, #G_stored#58, #G_stored#67, #G_stored#68, #G_stored#77, #G_stored#78, #G_stored#87, #G_stored#88, #frontier#0, #frontier_alt#3, #unvisited_alt#14, #unvisited_use_dense#18, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v12 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v18 = 1
    Finch.@finch_kernel function kernel_96dacbeacc084a838126f097f920e588(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17 .= false
        for v27 = 1:v18
            let v28 = v1[v27]
                let v29 = v0[v27]
                    if !isequal(Finch.logical_and(v29,iszero(v28)),false)
                        v17[v27] <<Finch.initwrite(false)>>= Finch.logical_and(v29,iszero(v28))
                    end
                end
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v1,v17,v12,v13,v14,v15,v16,v0
    end
end)

# block kernel 10
# arguments: ##unvisited_alt#14_stored#27 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#3_size#20 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#26 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#57 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#67 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#77 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#87 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_est#28 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#18 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#50, #G_stored#57, #G_stored#58, #G_stored#67, #G_stored#68, #G_stored#77, #G_stored#78, #G_stored#87, #G_stored#88, #frontier#0, #frontier_alt#3, #unvisited_alt#14, #unvisited_use_dense#18, G, frontier, level, level_idx, unvisited
# reuses kernel_71898a62973b4d6d94f6fb25890ae702

# block kernel 11
# arguments: #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#57 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#67 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#77 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#87 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_nnz_count#17 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_nnz_count#17_local#702 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##frontier#0_alt#50, #G_stored#57, #G_stored#58, #G_stored#67, #G_stored#68, #G_stored#77, #G_stored#78, #G_stored#87, #G_stored#88, #frontier#0, #frontier_alt#3, #unvisited_alt#14, G, frontier, level, level_idx, unvisited, #unvisited_nnz_count#17
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v18 = Finch.Scalar{0, Int64}(0)
        v19 = 1
    Finch.@finch_kernel function kernel_60a2acf2cdb44824a9d5a0fc6494b36a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v16 .= false
        v18 .= 0
        for v28 = 1:v19
            let v29 = v1[v28]
                let v30 = v0[v28]
                    v16[v28] <<Finch.initwrite(false)>>= Finch.logical_and(v30,iszero(v29))
                    v18[] += !isequal(Finch.logical_and(v30,iszero(v29)),false)
                end
            end
        end
        v17 .= 0
        v17[] := v18[]
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v1,v0,v12,v13,v14,v15,v16,v17
    end
end)

# block kernel 12
# arguments: #unvisited_stored#29 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#30 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#57 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#67 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#77 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#87 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#18 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#31 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#50, #G_stored#57, #G_stored#58, #G_stored#67, #G_stored#68, #G_stored#77, #G_stored#78, #G_stored#87, #G_stored#88, #frontier#0, #frontier_alt#3, #unvisited_alt#14, #unvisited_to_sparse#31, #unvisited_use_dense#18, G, frontier, level, level_idx, unvisited
# reuses kernel_516d0a4f8e4e4a8a87178cd6a4cd21f5

# block kernel 13
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#57 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#67 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#77 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#87 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#18 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#50, #G_stored#57, #G_stored#58, #G_stored#67, #G_stored#68, #G_stored#77, #G_stored#78, #G_stored#87, #G_stored#88, #frontier#0, #frontier_alt#3, #unvisited_alt#14, #unvisited_use_dense#18, G, frontier, level, level_idx, unvisited
# reuses kernel_787944c211a948be9bb4d55a44ca7a8c

# block kernel 14
# arguments: #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#57 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#67 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#77 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#87 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#18 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#50, #G_stored#57, #G_stored#58, #G_stored#67, #G_stored#68, #G_stored#77, #G_stored#78, #G_stored#87, #G_stored#88, #frontier#0, #frontier_alt#3, #unvisited_alt#14, #unvisited_use_dense#18, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v12 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v18 = 1
    Finch.@finch_kernel function kernel_146a458ec1034c5bba9109183807bb2d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        for v27 = 1:v18
            v0[v27] <<Finch.logical_and>>= iszero(v1[v27])
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v1,v0,v12,v13,v14,v15,v16,v17
    end
end)

# block kernel 15
# arguments: #unvisited_use_dense#18 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#57 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#67 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#77 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#87 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#50, #G_stored#57, #G_stored#58, #G_stored#67, #G_stored#68, #G_stored#77, #G_stored#78, #G_stored#87, #G_stored#88, #frontier#0, #frontier_alt#3, #unvisited_alt#14, #unvisited_in_dense#16, #unvisited_use_dense#18, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
    Finch.@finch_kernel function kernel_a1d3fa95f4ab4908a9ff6f96ef45e183(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v18,v0,v13,v14,v15,v16,v17
    end
end)

# block kernel 16
# arguments: ##frontier_alt#3_stored#56 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#57 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#59 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#0_alt#50_size#55 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#67 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#77 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#87 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_est#60 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#0_use_dense#54 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#50, ##frontier#0_use_dense#54, #G_stored#57, #G_stored#58, #G_stored#67, #G_stored#68, #G_stored#77, #G_stored#78, #G_stored#87, #G_stored#88, #frontier#0, #frontier_alt#3, #unvisited_alt#14, #unvisited_in_dense#16, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v15 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v22 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
    Finch.@finch_kernel function kernel_bc5fa5d20044433da56794e7db533f85(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v21[] := min((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)),v4[])
        v22[] := (v21[] > (0.04 * v4[]))
        return v5,v22,v1,v2,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20
    end
end)

# block kernel 17
# arguments: #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#57 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#67 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#77 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#87 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ###frontier#0_alt#50_nnz_count#53 :: FiberTensorFType(ElementLevelFType(fv=0)), ####frontier#0_alt#50_nnz_count#53_local#953 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##frontier#0_alt#50, #G_stored#57, #G_stored#58, #G_stored#67, #G_stored#68, #G_stored#77, #G_stored#78, #G_stored#87, #G_stored#88, #frontier#0, #frontier_alt#3, #unvisited_alt#14, #unvisited_in_dense#16, G, frontier, level, level_idx, unvisited, ###frontier#0_alt#50_nnz_count#53
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v13 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v19 = Finch.Scalar{0, Int64}(0)
        v20 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_f4506924d89745fc8ab292b6e5018c5d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v22)
        v17 .= false
        for v29 = 1:v20
            let v30 = v0[v29]
                if !isequal(v30,false)
                    for v31 = 1:v22
                        v17[v31] <<Finch.logical_or>>= Finch.logical_and(Finch.logical_and(v30,v1[v31,v29]),v2[v31])
                    end
                end
            end
        end
        v19 .= 0
        for v32 = 1:v22
            v19[] += !isequal(v17[v32],false)
        end
        v18 .= 0
        v18[] := v19[]
        return v17,v3,v4,v5,v6,v7,v8,v9,v10,v11,v0,v12,v13,v1,v14,v15,v16,v2,v18
    end
end)

# block kernel 18
# arguments: ###frontier#0_alt#50_stored#61 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#0_alt#50_size#62 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#57 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#67 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#77 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#87 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_use_dense#54 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#0_to_sparse#63 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#50, ##frontier#0_to_sparse#63, ##frontier#0_use_dense#54, #G_stored#57, #G_stored#58, #G_stored#67, #G_stored#68, #G_stored#77, #G_stored#78, #G_stored#87, #G_stored#88, #frontier#0, #frontier_alt#3, #unvisited_alt#14, #unvisited_in_dense#16, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v14 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v21 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
    Finch.@finch_kernel function kernel_6b034ee655d44c5ea85f872523d3bd7c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v20[] := (v0[] > (0.04 * v1[]))
        v21 .= false
        v21[] <<Finch.initwrite(false)>>= iszero(v20[])
        return v2,v21,v20,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19
    end
end)

# block kernel 19
# arguments: ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_use_dense#54 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#57 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#67 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#77 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#87 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#50, ##frontier#0_use_dense#54, #G_stored#57, #G_stored#58, #G_stored#67, #G_stored#68, #G_stored#77, #G_stored#78, #G_stored#87, #G_stored#88, #frontier#0, #frontier_alt#3, #unvisited_alt#14, #unvisited_in_dense#16, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v12 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v18 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v19 = 1
    Finch.@finch_kernel function kernel_98e70fb1bc484e43b4056ba1325f5bd8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v18 .= false
        for v28 = 1:v19
            let v29 = v0[v28]
                if !isequal(v29,false)
                    v18[v28] <<Finch.initwrite(false)>>= v29
                end
            end
        end
        return v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v18,v10,v11,v12,v13,v14,v15,v16,v17
    end
end)

# block kernel 20
# arguments: #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_use_dense#54 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#57 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#67 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#77 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#87 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#50, ##frontier#0_use_dense#54, #G_stored#57, #G_stored#58, #G_stored#67, #G_stored#68, #G_stored#77, #G_stored#78, #G_stored#87, #G_stored#88, #frontier#0, #frontier_alt#3, #unvisited_alt#14, #unvisited_in_dense#16, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v14 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v18 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v19 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_a8c8b62f7b714b7b8e21eab13fc04267(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v21)
        v18 .= false
        for v28 = 1:v19
            let v29 = v0[v28]
                if !isequal(v29,false)
                    for v30 = 1:v21
                        let v31 = v2[v30]
                            let v32 = v1[v30,v28]
                                if !isequal(Finch.logical_and(Finch.logical_and(v29,v32),v31),false)
                                    v18[v30] <<Finch.logical_or>>= Finch.logical_and(Finch.logical_and(v29,v32),v31)
                                end
                            end
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v18,v0,v13,v14,v1,v15,v16,v17,v2
    end
end)

# block kernel 21
# arguments: ##frontier#0_use_dense#54 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#57 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#67 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#77 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#87 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#52 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#50, ##frontier#0_in_dense#52, #G_stored#57, #G_stored#58, #G_stored#67, #G_stored#68, #G_stored#77, #G_stored#78, #G_stored#87, #G_stored#88, #frontier#0, #frontier_alt#3, #unvisited_alt#14, #unvisited_in_dense#16, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v13 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
    Finch.@finch_kernel function kernel_0fffa6eb794a4209b14772e6a1fc83fc(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v19 .= false
        v19[] <<Finch.initwrite(false)>>= v0[]
        return v1,v19,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18
    end
end)

# block kernel 22
# arguments: ##frontier_alt#3_stored#66 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#67 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#14_stored#69 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#0_alt#50_size#65 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#57 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#77 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#87 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_est#70 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#0_use_dense#64 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#50, ##frontier#0_use_dense#64, #G_stored#57, #G_stored#58, #G_stored#67, #G_stored#68, #G_stored#77, #G_stored#78, #G_stored#87, #G_stored#88, #frontier#0, #frontier_alt#3, #unvisited_alt#14, #unvisited_in_dense#16, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v15 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v22 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
    Finch.@finch_kernel function kernel_13b299897c7a4697924df08e1c3a20df(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v21[] := min((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)),v4[])
        v22[] := (v21[] > (0.04 * v4[]))
        return v5,v22,v6,v7,v1,v2,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20
    end
end)

# block kernel 23
# arguments: #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_stored#57 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#67 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#77 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#87 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ###frontier#0_alt#50_nnz_count#53 :: FiberTensorFType(ElementLevelFType(fv=0)), ####frontier#0_alt#50_nnz_count#53_local#1260 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##frontier#0_alt#50, #G_stored#57, #G_stored#58, #G_stored#67, #G_stored#68, #G_stored#77, #G_stored#78, #G_stored#87, #G_stored#88, #frontier#0, #frontier_alt#3, #unvisited_alt#14, #unvisited_in_dense#16, G, frontier, level, level_idx, unvisited, ###frontier#0_alt#50_nnz_count#53
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v12 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v19 = Finch.Scalar{0, Int64}(0)
        v20 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_f6742819e2f6466f95ce4376677619f0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v22)
        v17 .= false
        for v29 = 1:v20
            let v30 = v0[v29]
                if !isequal(v30,false)
                    for v31 = 1:v22
                        v17[v31] <<Finch.logical_or>>= Finch.logical_and(Finch.logical_and(v30,v1[v31,v29]),v2[Finch.follow(v31)])
                    end
                end
            end
        end
        v19 .= 0
        for v32 = 1:v22
            v19[] += !isequal(v17[v32],false)
        end
        v18 .= 0
        v18[] := v19[]
        return v17,v3,v4,v5,v6,v7,v8,v9,v10,v11,v0,v2,v12,v1,v13,v14,v15,v16,v18
    end
end)

# block kernel 24
# arguments: ###frontier#0_alt#50_stored#71 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#0_alt#50_size#72 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#57 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#67 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#77 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#87 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_use_dense#64 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#0_to_sparse#73 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#50, ##frontier#0_to_sparse#73, ##frontier#0_use_dense#64, #G_stored#57, #G_stored#58, #G_stored#67, #G_stored#68, #G_stored#77, #G_stored#78, #G_stored#87, #G_stored#88, #frontier#0, #frontier_alt#3, #unvisited_alt#14, #unvisited_in_dense#16, G, frontier, level, level_idx, unvisited
# reuses kernel_6b034ee655d44c5ea85f872523d3bd7c

# block kernel 25
# arguments: ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_use_dense#64 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#57 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#67 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#77 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#87 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#50, ##frontier#0_use_dense#64, #G_stored#57, #G_stored#58, #G_stored#67, #G_stored#68, #G_stored#77, #G_stored#78, #G_stored#87, #G_stored#88, #frontier#0, #frontier_alt#3, #unvisited_alt#14, #unvisited_in_dense#16, G, frontier, level, level_idx, unvisited
# reuses kernel_98e70fb1bc484e43b4056ba1325f5bd8

# block kernel 26
# arguments: #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_use_dense#64 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#57 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#67 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#77 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#87 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_in_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#50, ##frontier#0_use_dense#64, #G_stored#57, #G_stored#58, #G_stored#67, #G_stored#68, #G_stored#77, #G_stored#78, #G_stored#87, #G_stored#88, #frontier#0, #frontier_alt#3, #unvisited_alt#14, #unvisited_in_dense#16, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v13 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v18 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v19 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_0b83a9f96ba044fcaf0a3b70e1efab6f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v21)
        v18 .= false
        for v28 = 1:v19
            let v29 = v0[v28]
                if !isequal(v29,false)
                    for v30 = 1:v21
                        let v31 = v2[Finch.follow(v30)]
                            let v32 = v1[v30,v28]
                                if !isequal(Finch.logical_and(Finch.logical_and(v29,v32),v31),false)
                                    v18[v30] <<Finch.logical_or>>= Finch.logical_and(Finch.logical_and(v29,v32),v31)
                                end
                            end
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v18,v0,v2,v13,v1,v14,v15,v16,v17
    end
end)

# block kernel 27
# arguments: ##frontier#0_use_dense#64 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#57 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#67 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#77 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#87 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#52 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#50, ##frontier#0_in_dense#52, #G_stored#57, #G_stored#58, #G_stored#67, #G_stored#68, #G_stored#77, #G_stored#78, #G_stored#87, #G_stored#88, #frontier#0, #frontier_alt#3, #unvisited_alt#14, #unvisited_in_dense#16, G, frontier, level, level_idx, unvisited
# reuses kernel_0fffa6eb794a4209b14772e6a1fc83fc

# block kernel 28
# arguments: level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#57 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#67 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#77 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#87 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #level_idx_local#304 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##frontier#0_alt#50, #G_stored#57, #G_stored#58, #G_stored#67, #G_stored#68, #G_stored#77, #G_stored#78, #G_stored#87, #G_stored#88, #frontier#0, #frontier_alt#3, #unvisited_alt#14, #unvisited_in_dense#16, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v2 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v15 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v18 = Finch.Scalar{0, Int64}(0)
        v19 = 1
    Finch.@finch_kernel function kernel_2dc984ebc0874d549cfde3b84b83f472(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v18 .= 0
        v18[] := v2[]
        for v28 = 1:v19
            v0[v28] |= (v1[v28] * v18[])
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v1,v0,v2,v17
    end
end)

# block kernel 29
# arguments: #frontier_size#34 :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_stored#35 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#57 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#67 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#77 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#87 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_size#33 :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_negated#36 :: FiberTensorFType(ElementLevelFType(fv=0.0))
# produces: ##frontier#0_alt#50, #G_stored#57, #G_stored#58, #G_stored#67, #G_stored#68, #G_stored#77, #G_stored#78, #G_stored#87, #G_stored#88, #frontier#0, #frontier_alt#3, #frontier_negated#36, #unvisited_alt#14, #unvisited_size#33, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v14 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
    Finch.@finch_kernel function kernel_145426f2eb9d4d0ab856359b334d95c9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v20[] := (v0[] - v1[])
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v20,v13,v14,v15,v16,v17,v18,v19
    end
end)

# block kernel 30
# arguments: #unvisited_stored#37 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_negated#36 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#33 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#57 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#67 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#77 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#87 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_est#38 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#32 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#50, #G_stored#57, #G_stored#58, #G_stored#67, #G_stored#68, #G_stored#77, #G_stored#78, #G_stored#87, #G_stored#88, #frontier#0, #frontier_alt#3, #unvisited_alt#14, #unvisited_use_dense#32, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v21 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
    Finch.@finch_kernel function kernel_b4712df5c2294ae3bff251f19f52a145(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v20[] := min(min(v0[],max(v1[],1)),v2[])
        v21[] := (v20[] > (0.04 * v2[]))
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v21,v15,v16,v17,v18,v19
    end
end)

# block kernel 31
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#57 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#67 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#77 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#87 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_nnz_count#17 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_nnz_delta#1613 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_nnz_delta#1613_local#1663 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##frontier#0_alt#50, #G_stored#57, #G_stored#58, #G_stored#67, #G_stored#68, #G_stored#77, #G_stored#78, #G_stored#87, #G_stored#88, #frontier#0, #frontier_alt#3, #unvisited_alt#14, G, frontier, level, level_idx, unvisited, #unvisited_nnz_count#17
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v17 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v18 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v19 = Finch.Scalar{0, Int64}(0)
        v20 = 1
    Finch.@finch_kernel function kernel_17dcb46c7b11496ba135e06bb809a7f2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v19 .= 0
        for v29 = 1:v20
            v19[] += Finch.logical_and(v0[v29],v1[v29])
        end
        v17[] += -(v19[])
        for v30 = 1:v20
            v0[v30] <<Finch.logical_and>>= iszero(v1[v30])
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v1,v15,v16,v0,v17
    end
end)

# block kernel 32
# arguments: #unvisited_stored#39 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#40 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#57 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#67 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#77 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#87 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#32 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#41 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#50, #G_stored#57, #G_stored#58, #G_stored#67, #G_stored#68, #G_stored#77, #G_stored#78, #G_stored#87, #G_stored#88, #frontier#0, #frontier_alt#3, #unvisited_alt#14, #unvisited_to_sparse#41, #unvisited_use_dense#32, G, frontier, level, level_idx, unvisited
# reuses kernel_516d0a4f8e4e4a8a87178cd6a4cd21f5

# block kernel 33
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#57 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#67 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#77 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#87 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#32 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#50, #G_stored#57, #G_stored#58, #G_stored#67, #G_stored#68, #G_stored#77, #G_stored#78, #G_stored#87, #G_stored#88, #frontier#0, #frontier_alt#3, #unvisited_alt#14, #unvisited_use_dense#32, G, frontier, level, level_idx, unvisited
# reuses kernel_787944c211a948be9bb4d55a44ca7a8c

# block kernel 34
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#57 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#67 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#77 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#87 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#32 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#50, #G_stored#57, #G_stored#58, #G_stored#67, #G_stored#68, #G_stored#77, #G_stored#78, #G_stored#87, #G_stored#88, #frontier#0, #frontier_alt#3, #unvisited_alt#14, #unvisited_use_dense#32, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v18 = 1
    Finch.@finch_kernel function kernel_14bf555e235149e498c66a1adebe44e7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17 .= false
        for v27 = 1:v18
            let v28 = v1[v27]
                let v29 = v0[v27]
                    if !isequal(Finch.logical_and(v29,iszero(v28)),false)
                        v17[v27] <<Finch.initwrite(false)>>= Finch.logical_and(v29,iszero(v28))
                    end
                end
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v17,v13,v14,v1,v15,v16,v0
    end
end)

# block kernel 35
# arguments: #frontier_size#34 :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_stored#35 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#57 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#67 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#77 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#87 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_size#42 :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_negated#43 :: FiberTensorFType(ElementLevelFType(fv=0.0))
# produces: ##frontier#0_alt#50, #G_stored#57, #G_stored#58, #G_stored#67, #G_stored#68, #G_stored#77, #G_stored#78, #G_stored#87, #G_stored#88, #frontier#0, #frontier_alt#3, #frontier_negated#43, #unvisited_alt#14, #unvisited_size#42, G, frontier, level, level_idx, unvisited
# reuses kernel_145426f2eb9d4d0ab856359b334d95c9

# block kernel 36
# arguments: ##unvisited_alt#14_stored#44 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_negated#43 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#42 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#57 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#67 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#77 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#87 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_est#45 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#32 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#50, #G_stored#57, #G_stored#58, #G_stored#67, #G_stored#68, #G_stored#77, #G_stored#78, #G_stored#87, #G_stored#88, #frontier#0, #frontier_alt#3, #unvisited_alt#14, #unvisited_use_dense#32, G, frontier, level, level_idx, unvisited
# reuses kernel_b4712df5c2294ae3bff251f19f52a145

# block kernel 37
# arguments: #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#57 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#67 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#77 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#87 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_nnz_count#17 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_nnz_count#17_local#1959 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##frontier#0_alt#50, #G_stored#57, #G_stored#58, #G_stored#67, #G_stored#68, #G_stored#77, #G_stored#78, #G_stored#87, #G_stored#88, #frontier#0, #frontier_alt#3, #unvisited_alt#14, G, frontier, level, level_idx, unvisited, #unvisited_nnz_count#17
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v18 = Finch.Scalar{0, Int64}(0)
        v19 = 1
    Finch.@finch_kernel function kernel_96cc08bcf4234b339bc6721ae1fec00f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v16 .= false
        v18 .= 0
        for v28 = 1:v19
            let v29 = v1[v28]
                let v30 = v0[v28]
                    v16[v28] <<Finch.initwrite(false)>>= Finch.logical_and(v30,iszero(v29))
                    v18[] += !isequal(Finch.logical_and(v30,iszero(v29)),false)
                end
            end
        end
        v17 .= 0
        v17[] := v18[]
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v0,v13,v1,v14,v15,v16,v17
    end
end)

# block kernel 38
# arguments: #unvisited_stored#46 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#47 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#57 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#67 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#77 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#87 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#32 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#48 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#50, #G_stored#57, #G_stored#58, #G_stored#67, #G_stored#68, #G_stored#77, #G_stored#78, #G_stored#87, #G_stored#88, #frontier#0, #frontier_alt#3, #unvisited_alt#14, #unvisited_to_sparse#48, #unvisited_use_dense#32, G, frontier, level, level_idx, unvisited
# reuses kernel_516d0a4f8e4e4a8a87178cd6a4cd21f5

# block kernel 39
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#57 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#67 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#77 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#87 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#32 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#50, #G_stored#57, #G_stored#58, #G_stored#67, #G_stored#68, #G_stored#77, #G_stored#78, #G_stored#87, #G_stored#88, #frontier#0, #frontier_alt#3, #unvisited_alt#14, #unvisited_use_dense#32, G, frontier, level, level_idx, unvisited
# reuses kernel_787944c211a948be9bb4d55a44ca7a8c

# block kernel 40
# arguments: #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#57 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#67 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#77 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#87 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#32 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#50, #G_stored#57, #G_stored#58, #G_stored#67, #G_stored#68, #G_stored#77, #G_stored#78, #G_stored#87, #G_stored#88, #frontier#0, #frontier_alt#3, #unvisited_alt#14, #unvisited_use_dense#32, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v18 = 1
    Finch.@finch_kernel function kernel_a5f0560ba0b14ad290ec0132cec671fe(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        for v27 = 1:v18
            v0[v27] <<Finch.logical_and>>= iszero(v1[v27])
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v0,v13,v14,v1,v15,v16,v17
    end
end)

# block kernel 41
# arguments: #unvisited_use_dense#32 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#57 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#67 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#77 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#87 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#50, #G_stored#57, #G_stored#58, #G_stored#67, #G_stored#68, #G_stored#77, #G_stored#78, #G_stored#87, #G_stored#88, #frontier#0, #frontier_alt#3, #unvisited_alt#14, #unvisited_in_dense#16, #unvisited_use_dense#32, G, frontier, level, level_idx, unvisited
# reuses kernel_a1d3fa95f4ab4908a9ff6f96ef45e183

# block kernel 42
# arguments: #frontier_stored#76 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#77 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#79 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#0_alt#50_size#75 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#57 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#67 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#87 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_est#80 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#0_use_dense#74 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#50, ##frontier#0_use_dense#74, #G_stored#57, #G_stored#58, #G_stored#67, #G_stored#68, #G_stored#77, #G_stored#78, #G_stored#87, #G_stored#88, #frontier#0, #frontier_alt#3, #unvisited_alt#14, #unvisited_in_dense#16, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v15 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v22 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
    Finch.@finch_kernel function kernel_06f37f861de14f4baf941ce59825f057(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v21[] := min((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)),v4[])
        v22[] := (v21[] > (0.04 * v4[]))
        return v5,v22,v6,v7,v8,v9,v1,v2,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20
    end
end)

# block kernel 43
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#57 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#67 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#77 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#87 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ###frontier#0_alt#50_nnz_count#53 :: FiberTensorFType(ElementLevelFType(fv=0)), ####frontier#0_alt#50_nnz_count#53_local#2210 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##frontier#0_alt#50, #G_stored#57, #G_stored#58, #G_stored#67, #G_stored#68, #G_stored#77, #G_stored#78, #G_stored#87, #G_stored#88, #frontier#0, #frontier_alt#3, #unvisited_alt#14, #unvisited_in_dense#16, G, frontier, level, level_idx, unvisited, ###frontier#0_alt#50_nnz_count#53
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v14 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v19 = Finch.Scalar{0, Int64}(0)
        v20 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_745e75ae9a3c4b60be156732cbd8e7a6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v22)
        v17 .= false
        for v29 = 1:v20
            let v30 = v0[v29]
                if !isequal(v30,false)
                    for v31 = 1:v22
                        v17[v31] <<Finch.logical_or>>= Finch.logical_and(Finch.logical_and(v30,v1[v31,v29]),v2[v31])
                    end
                end
            end
        end
        v19 .= 0
        for v32 = 1:v22
            v19[] += !isequal(v17[v32],false)
        end
        v18 .= 0
        v18[] := v19[]
        return v17,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v1,v0,v15,v16,v2,v18
    end
end)

# block kernel 44
# arguments: ###frontier#0_alt#50_stored#81 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#0_alt#50_size#82 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#57 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#67 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#77 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#87 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_use_dense#74 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#0_to_sparse#83 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#50, ##frontier#0_to_sparse#83, ##frontier#0_use_dense#74, #G_stored#57, #G_stored#58, #G_stored#67, #G_stored#68, #G_stored#77, #G_stored#78, #G_stored#87, #G_stored#88, #frontier#0, #frontier_alt#3, #unvisited_alt#14, #unvisited_in_dense#16, G, frontier, level, level_idx, unvisited
# reuses kernel_6b034ee655d44c5ea85f872523d3bd7c

# block kernel 45
# arguments: ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_use_dense#74 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#57 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#67 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#77 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#87 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#50, ##frontier#0_use_dense#74, #G_stored#57, #G_stored#58, #G_stored#67, #G_stored#68, #G_stored#77, #G_stored#78, #G_stored#87, #G_stored#88, #frontier#0, #frontier_alt#3, #unvisited_alt#14, #unvisited_in_dense#16, G, frontier, level, level_idx, unvisited
# reuses kernel_98e70fb1bc484e43b4056ba1325f5bd8

# block kernel 46
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_use_dense#74 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#57 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#67 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#77 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#87 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#50, ##frontier#0_use_dense#74, #G_stored#57, #G_stored#58, #G_stored#67, #G_stored#68, #G_stored#77, #G_stored#78, #G_stored#87, #G_stored#88, #frontier#0, #frontier_alt#3, #unvisited_alt#14, #unvisited_in_dense#16, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v15 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v18 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v19 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_2d79696149fc498d9f9ce8b754e71e76(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v21)
        v18 .= false
        for v28 = 1:v19
            let v29 = v0[v28]
                if !isequal(v29,false)
                    for v30 = 1:v21
                        let v31 = v2[v30]
                            let v32 = v1[v30,v28]
                                if !isequal(Finch.logical_and(Finch.logical_and(v29,v32),v31),false)
                                    v18[v30] <<Finch.logical_or>>= Finch.logical_and(Finch.logical_and(v29,v32),v31)
                                end
                            end
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v18,v13,v14,v15,v1,v0,v16,v17,v2
    end
end)

# block kernel 47
# arguments: ##frontier#0_use_dense#74 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#57 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#67 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#77 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#87 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#52 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#50, ##frontier#0_in_dense#52, #G_stored#57, #G_stored#58, #G_stored#67, #G_stored#68, #G_stored#77, #G_stored#78, #G_stored#87, #G_stored#88, #frontier#0, #frontier_alt#3, #unvisited_alt#14, #unvisited_in_dense#16, G, frontier, level, level_idx, unvisited
# reuses kernel_0fffa6eb794a4209b14772e6a1fc83fc

# block kernel 48
# arguments: #frontier_stored#86 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#87 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#14_stored#89 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#0_alt#50_size#85 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#57 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#67 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#77 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_est#90 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#0_use_dense#84 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#50, ##frontier#0_use_dense#84, #G_stored#57, #G_stored#58, #G_stored#67, #G_stored#68, #G_stored#77, #G_stored#78, #G_stored#87, #G_stored#88, #frontier#0, #frontier_alt#3, #unvisited_alt#14, #unvisited_in_dense#16, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v15 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v22 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
    Finch.@finch_kernel function kernel_1442555293ea44228e197ec877cea638(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v21[] := min((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)),v4[])
        v22[] := (v21[] > (0.04 * v4[]))
        return v5,v22,v6,v7,v8,v9,v10,v11,v1,v2,v12,v13,v14,v15,v16,v17,v18,v19,v20
    end
end)

# block kernel 49
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_stored#57 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#67 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#77 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#87 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ###frontier#0_alt#50_nnz_count#53 :: FiberTensorFType(ElementLevelFType(fv=0)), ####frontier#0_alt#50_nnz_count#53_local#2517 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##frontier#0_alt#50, #G_stored#57, #G_stored#58, #G_stored#67, #G_stored#68, #G_stored#77, #G_stored#78, #G_stored#87, #G_stored#88, #frontier#0, #frontier_alt#3, #unvisited_alt#14, #unvisited_in_dense#16, G, frontier, level, level_idx, unvisited, ###frontier#0_alt#50_nnz_count#53
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v19 = Finch.Scalar{0, Int64}(0)
        v20 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_e6452e363ff74086b85f5cfa8533da3b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v22)
        v17 .= false
        for v29 = 1:v20
            let v30 = v0[v29]
                if !isequal(v30,false)
                    for v31 = 1:v22
                        v17[v31] <<Finch.logical_or>>= Finch.logical_and(Finch.logical_and(v30,v1[v31,v29]),v2[Finch.follow(v31)])
                    end
                end
            end
        end
        v19 .= 0
        for v32 = 1:v22
            v19[] += !isequal(v17[v32],false)
        end
        v18 .= 0
        v18[] := v19[]
        return v17,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v2,v13,v1,v0,v14,v15,v16,v18
    end
end)

# block kernel 50
# arguments: ###frontier#0_alt#50_stored#91 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#0_alt#50_size#92 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#57 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#67 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#77 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#87 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_use_dense#84 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#0_to_sparse#93 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#50, ##frontier#0_to_sparse#93, ##frontier#0_use_dense#84, #G_stored#57, #G_stored#58, #G_stored#67, #G_stored#68, #G_stored#77, #G_stored#78, #G_stored#87, #G_stored#88, #frontier#0, #frontier_alt#3, #unvisited_alt#14, #unvisited_in_dense#16, G, frontier, level, level_idx, unvisited
# reuses kernel_6b034ee655d44c5ea85f872523d3bd7c

# block kernel 51
# arguments: ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_use_dense#84 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#57 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#67 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#77 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#87 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#50, ##frontier#0_use_dense#84, #G_stored#57, #G_stored#58, #G_stored#67, #G_stored#68, #G_stored#77, #G_stored#78, #G_stored#87, #G_stored#88, #frontier#0, #frontier_alt#3, #unvisited_alt#14, #unvisited_in_dense#16, G, frontier, level, level_idx, unvisited
# reuses kernel_98e70fb1bc484e43b4056ba1325f5bd8

# block kernel 52
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_use_dense#84 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#57 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#67 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#77 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#87 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#50, ##frontier#0_use_dense#84, #G_stored#57, #G_stored#58, #G_stored#67, #G_stored#68, #G_stored#77, #G_stored#78, #G_stored#87, #G_stored#88, #frontier#0, #frontier_alt#3, #unvisited_alt#14, #unvisited_in_dense#16, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v18 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v19 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_e2273aa6d818496baa595ca65fc1af53(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v21)
        v18 .= false
        for v28 = 1:v19
            let v29 = v0[v28]
                if !isequal(v29,false)
                    for v30 = 1:v21
                        let v31 = v2[Finch.follow(v30)]
                            let v32 = v1[v30,v28]
                                if !isequal(Finch.logical_and(Finch.logical_and(v29,v32),v31),false)
                                    v18[v30] <<Finch.logical_or>>= Finch.logical_and(Finch.logical_and(v29,v32),v31)
                                end
                            end
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v18,v13,v2,v14,v1,v0,v15,v16,v17
    end
end)

# block kernel 53
# arguments: ##frontier#0_use_dense#84 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#57 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#67 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#77 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#87 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#52 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#50, ##frontier#0_in_dense#52, #G_stored#57, #G_stored#58, #G_stored#67, #G_stored#68, #G_stored#77, #G_stored#78, #G_stored#87, #G_stored#88, #frontier#0, #frontier_alt#3, #unvisited_alt#14, #unvisited_in_dense#16, G, frontier, level, level_idx, unvisited
# reuses kernel_0fffa6eb794a4209b14772e6a1fc83fc

# block kernel 54
# arguments: ##frontier#0_stored#9 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#3_size#8 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#52 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#57 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#67 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#77 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#87 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_est#10 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#7 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#50, ##frontier#0_in_dense#52, #G_stored#57, #G_stored#58, #G_stored#67, #G_stored#68, #G_stored#77, #G_stored#78, #G_stored#87, #G_stored#88, #frontier#0, #frontier_alt#3, #frontier_use_dense#7, #unvisited_alt#14, #unvisited_in_dense#16, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v15 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v22 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
    Finch.@finch_kernel function kernel_509a0b3c1a344cec835bf7b9fac1ed09(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v21[] := min(max(v0[],1),v1[])
        v22[] := (v21[] > (0.04 * v1[]))
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v22,v14,v15,v16,v17,v18,v19,v20
    end
end)

# block kernel 55
# arguments: ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#52 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#57 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#67 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#77 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#87 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier_alt#3_nnz_count#6 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier_alt#3_nnz_count#6_local#2875 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##frontier#0_alt#50, ##frontier#0_in_dense#52, #G_stored#57, #G_stored#58, #G_stored#67, #G_stored#68, #G_stored#77, #G_stored#78, #G_stored#87, #G_stored#88, #frontier#0, #frontier_alt#3, #unvisited_alt#14, #unvisited_in_dense#16, G, frontier, level, level_idx, unvisited, ##frontier_alt#3_nnz_count#6
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v12 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v20 = Finch.Scalar{0, Int64}(0)
        v21 = 1
    Finch.@finch_kernel function kernel_3760a43c665e4d46a5c1e551d2ab4636(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v18 .= false
        v20 .= 0
        for v30 = 1:v21
            let v31 = v0[v30]
                v18[v30] <<Finch.initwrite(false)>>= v31
                v20[] += !isequal(v31,false)
            end
        end
        v19 .= 0
        v19[] := v20[]
        return v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v18,v11,v12,v13,v14,v15,v16,v17,v19
    end
end)

# block kernel 56
# arguments: ##frontier_alt#3_stored#11 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#3_size#12 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#52 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#57 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#67 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#77 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#87 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#7 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#13 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#50, ##frontier#0_in_dense#52, #G_stored#57, #G_stored#58, #G_stored#67, #G_stored#68, #G_stored#77, #G_stored#78, #G_stored#87, #G_stored#88, #frontier#0, #frontier_alt#3, #frontier_to_sparse#13, #frontier_use_dense#7, #unvisited_alt#14, #unvisited_in_dense#16, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v15 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v22 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
    Finch.@finch_kernel function kernel_170462b7eeb84ace80ff54aea2e0d813(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v21[] := (v0[] > (0.04 * v1[]))
        v22 .= false
        v22[] <<Finch.initwrite(false)>>= iszero(v21[])
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v22,v21,v14,v15,v16,v17,v18,v19,v20
    end
end)

# block kernel 57
# arguments: ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#52 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#57 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#67 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#77 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#87 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#7 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#50, ##frontier#0_in_dense#52, #G_stored#57, #G_stored#58, #G_stored#67, #G_stored#68, #G_stored#77, #G_stored#78, #G_stored#87, #G_stored#88, #frontier#0, #frontier_alt#3, #frontier_use_dense#7, #unvisited_alt#14, #unvisited_in_dense#16, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v14 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v19 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v20 = 1
    Finch.@finch_kernel function kernel_c549c130715246c39eb7a16ff6ec368d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v19 .= false
        for v29 = 1:v20
            let v30 = v0[v29]
                if !isequal(v30,false)
                    v19[v29] <<Finch.initwrite(false)>>= v30
                end
            end
        end
        return v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v19,v16,v17,v18
    end
end)

# block kernel 58
# arguments: ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#52 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#57 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#67 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#77 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#87 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#7 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#50, ##frontier#0_in_dense#52, #G_stored#57, #G_stored#58, #G_stored#67, #G_stored#68, #G_stored#77, #G_stored#78, #G_stored#87, #G_stored#88, #frontier#0, #frontier_alt#3, #frontier_use_dense#7, #unvisited_alt#14, #unvisited_in_dense#16, G, frontier, level, level_idx, unvisited
# reuses kernel_c549c130715246c39eb7a16ff6ec368d

# block kernel 59
# arguments: ##frontier#0_stored#9 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#3_size#8 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#52 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#57 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#67 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#77 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#87 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_est#10 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#7 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#50, ##frontier#0_in_dense#52, #G_stored#57, #G_stored#58, #G_stored#67, #G_stored#68, #G_stored#77, #G_stored#78, #G_stored#87, #G_stored#88, #frontier#0, #frontier_alt#3, #frontier_use_dense#7, #unvisited_alt#14, #unvisited_in_dense#16, G, frontier, level, level_idx, unvisited
# reuses kernel_509a0b3c1a344cec835bf7b9fac1ed09

# block kernel 60
# arguments: #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#52 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#57 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#67 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#77 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#87 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier_alt#3_nnz_count#6 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier_alt#3_nnz_count#6_local#3138 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##frontier#0_alt#50, ##frontier#0_in_dense#52, #G_stored#57, #G_stored#58, #G_stored#67, #G_stored#68, #G_stored#77, #G_stored#78, #G_stored#87, #G_stored#88, #frontier#0, #frontier_alt#3, #unvisited_alt#14, #unvisited_in_dense#16, G, frontier, level, level_idx, unvisited, ##frontier_alt#3_nnz_count#6
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v12 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v20 = Finch.Scalar{0, Int64}(0)
        v21 = 1
    Finch.@finch_kernel function kernel_b2b9a719df9d42b1a70776513f57642a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v18 .= false
        v20 .= 0
        for v30 = 1:v21
            let v31 = v0[v30]
                v18[v30] <<Finch.initwrite(false)>>= v31
                v20[] += !isequal(v31,false)
            end
        end
        v19 .= 0
        v19[] := v20[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v0,v18,v11,v12,v13,v14,v15,v16,v17,v19
    end
end)

# block kernel 61
# arguments: ##frontier_alt#3_stored#11 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#3_size#12 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#52 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#57 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#67 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#77 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#87 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#7 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#13 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#50, ##frontier#0_in_dense#52, #G_stored#57, #G_stored#58, #G_stored#67, #G_stored#68, #G_stored#77, #G_stored#78, #G_stored#87, #G_stored#88, #frontier#0, #frontier_alt#3, #frontier_to_sparse#13, #frontier_use_dense#7, #unvisited_alt#14, #unvisited_in_dense#16, G, frontier, level, level_idx, unvisited
# reuses kernel_170462b7eeb84ace80ff54aea2e0d813

# block kernel 62
# arguments: #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#52 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#57 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#67 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#77 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#87 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#7 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#50, ##frontier#0_in_dense#52, #G_stored#57, #G_stored#58, #G_stored#67, #G_stored#68, #G_stored#77, #G_stored#78, #G_stored#87, #G_stored#88, #frontier#0, #frontier_alt#3, #frontier_use_dense#7, #unvisited_alt#14, #unvisited_in_dense#16, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v12 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v14 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v19 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v20 = 1
    Finch.@finch_kernel function kernel_d2a55a03727a4d3887bb0abfd46864d9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v19 .= false
        for v29 = 1:v20
            let v30 = v0[v29]
                if !isequal(v30,false)
                    v19[v29] <<Finch.initwrite(false)>>= v30
                end
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v0,v12,v13,v14,v15,v19,v16,v17,v18
    end
end)

# block kernel 63
# arguments: #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#52 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#57 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#67 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#77 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#87 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#7 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#50, ##frontier#0_in_dense#52, #G_stored#57, #G_stored#58, #G_stored#67, #G_stored#68, #G_stored#77, #G_stored#78, #G_stored#87, #G_stored#88, #frontier#0, #frontier_alt#3, #frontier_use_dense#7, #unvisited_alt#14, #unvisited_in_dense#16, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v14 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v19 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v20 = 1
    Finch.@finch_kernel function kernel_1a887dee99af4d8eab8175165ecad2a4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v19 .= false
        for v29 = 1:v20
            let v30 = v0[v29]
                if !isequal(v30,false)
                    v19[v29] <<Finch.initwrite(false)>>= v30
                end
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v0,v11,v12,v13,v14,v15,v19,v16,v17,v18
    end
end)

# block kernel 64
# arguments: #frontier_use_dense#7 :: FiberTensorFType(ElementLevelFType(fv=False)), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#52 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#57 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#67 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#77 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#87 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#5 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#50, ##frontier#0_in_dense#52, #G_stored#57, #G_stored#58, #G_stored#67, #G_stored#68, #G_stored#77, #G_stored#78, #G_stored#87, #G_stored#88, #frontier#0, #frontier_alt#3, #frontier_in_dense#5, #frontier_use_dense#7, #unvisited_alt#14, #unvisited_in_dense#16, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v15 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
    Finch.@finch_kernel function kernel_271d447070004d5cacb9cab97fa16a8b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v20 .= false
        v20[] <<Finch.initwrite(false)>>= v0[]
        v1[] += 1
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v20,v0,v14,v15,v16,v17,v18,v1,v19
    end
end)

# block kernel 65
# arguments: #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#52 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#57 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#67 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#77 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#87 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#5 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #nonempty_local#3348 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#50, ##frontier#0_in_dense#52, #G_stored#57, #G_stored#58, #G_stored#67, #G_stored#68, #G_stored#77, #G_stored#78, #G_stored#87, #G_stored#88, #frontier#0, #frontier_alt#3, #frontier_in_dense#5, #unvisited_alt#14, #unvisited_in_dense#16, G, frontier, level, level_idx, nonempty, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v12 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v14 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v21 = Finch.Scalar{false, Bool}(false)
        v22 = 1
    Finch.@finch_kernel function kernel_49897c50b34e4adfa441162841d01ebb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v21 .= false
        for v31 = 1:v22
            v21[] <<Finch.logical_or>>= v0[v31]
        end
        v20 .= false
        v20[] := v21[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v0,v12,v13,v14,v15,v16,v17,v18,v20,v19
    end
end)

# block kernel 66
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#52 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#57 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#67 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#77 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#87 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#5 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #nonempty_local#3403 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#50, ##frontier#0_in_dense#52, #G_stored#57, #G_stored#58, #G_stored#67, #G_stored#68, #G_stored#77, #G_stored#78, #G_stored#87, #G_stored#88, #frontier#0, #frontier_alt#3, #frontier_in_dense#5, #unvisited_alt#14, #unvisited_in_dense#16, G, frontier, level, level_idx, nonempty, unvisited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))))
        v15 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v21 = Finch.Scalar{false, Bool}(false)
        v22 = 1
    Finch.@finch_kernel function kernel_f187301a237a484c97da037254ec5f7b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v21 .= false
        for v31 = 1:v22
            v21[] <<Finch.logical_or>>= v0[v31]
        end
        v20 .= false
        v20[] := v21[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v0,v17,v18,v20,v19
    end
end)

# block kernel 67
# arguments: #unvisited_in_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#0_in_dense#52 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #unvisited_in_alt#49 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_in_dense#52, #unvisited_in_alt#49, level
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v1 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
    Finch.@finch_kernel function kernel_f9cc3d06bbba44dbb1caca8584923970(v0,v1,v2,v3)
        v3 .= false
        v3[] <<Finch.initwrite(false)>>= iszero(v0[])
        return v1,v3,v2
    end
end)

glam_alloc_1() = Finch.Tensor(Finch.ElementLevel(0, glam_buffer(Vector{Int64}(undef, 1))))
const GLAM_POOL_1 = glam_pool(typeof(glam_alloc_1()))
glam_alloc_2() = Finch.Tensor(Finch.ElementLevel(false, glam_buffer(Vector{Bool}(undef, 1))))
const GLAM_POOL_2 = glam_pool(typeof(glam_alloc_2()))
glam_alloc_3() = Finch.Tensor(Finch.ElementLevel(0.0, glam_buffer(Vector{Float64}(undef, 1))))
const GLAM_POOL_3 = glam_pool(typeof(glam_alloc_3()))
glam_alloc_4(d1) = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, glam_buffer(fill(Bool(false), d1))), d1, glam_index_buffer(zeros(Int64, 2)), glam_buffer(zeros(Bool, d1)), glam_index_buffer(Int64[])))
const GLAM_POOL_4 = glam_pool(typeof(glam_alloc_4(1)))
glam_alloc_5(d1) = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, glam_buffer(Vector{Bool}(undef, d1))), d1))
const GLAM_POOL_5 = glam_pool(typeof(glam_alloc_5(1)))

function bfs(G, source)
    local nG0, frontier, level, unvisited, _unvisited_nnz_count_17, level_idx, nonempty, __unvisited_nnz_count_17_local_116, _init_arg_1, _frontier_0, _init_arg_4, _frontier_alt_3, __frontier_alt_3_nnz_count_6, _frontier_in_dense_5, _init_arg_15, _unvisited_alt_14, _unvisited_in_dense_16, _init_arg_51, __frontier_0_alt_50, ___frontier_0_alt_50_nnz_count_53, __frontier_0_in_dense_52, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _level_idx_local_255, __frontier_alt_3_size_20, _unvisited_size_19, _unvisited_stored_21, _unvisited_est_22, _unvisited_use_dense_18, _unvisited_nnz_delta_407, __unvisited_nnz_delta_407_local_457, _unvisited_stored_23, _unvisited_size_24, _unvisited_to_sparse_25, _unvisited_size_26, __unvisited_alt_14_stored_27, _unvisited_est_28, __unvisited_nnz_count_17_local_702, _unvisited_stored_29, _unvisited_size_30, _unvisited_to_sparse_31, ___frontier_0_alt_50_size_55, __frontier_alt_3_stored_56, _unvisited_stored_59, __frontier_0_est_60, __frontier_0_use_dense_54, ____frontier_0_alt_50_nnz_count_53_local_953, ___frontier_0_alt_50_stored_61, ___frontier_0_alt_50_size_62, __frontier_0_to_sparse_63, ___frontier_0_alt_50_size_65, __frontier_alt_3_stored_66, __unvisited_alt_14_stored_69, __frontier_0_est_70, __frontier_0_use_dense_64, ____frontier_0_alt_50_nnz_count_53_local_1260, ___frontier_0_alt_50_stored_71, ___frontier_0_alt_50_size_72, __frontier_0_to_sparse_73, _level_idx_local_304, _frontier_size_34, _frontier_stored_35, _unvisited_size_33, _frontier_negated_36, _unvisited_stored_37, _unvisited_est_38, _unvisited_use_dense_32, _unvisited_nnz_delta_1613, __unvisited_nnz_delta_1613_local_1663, _unvisited_stored_39, _unvisited_size_40, _unvisited_to_sparse_41, _unvisited_size_42, _frontier_negated_43, __unvisited_alt_14_stored_44, _unvisited_est_45, __unvisited_nnz_count_17_local_1959, _unvisited_stored_46, _unvisited_size_47, _unvisited_to_sparse_48, ___frontier_0_alt_50_size_75, _frontier_stored_76, _unvisited_stored_79, __frontier_0_est_80, __frontier_0_use_dense_74, ____frontier_0_alt_50_nnz_count_53_local_2210, ___frontier_0_alt_50_stored_81, ___frontier_0_alt_50_size_82, __frontier_0_to_sparse_83, ___frontier_0_alt_50_size_85, _frontier_stored_86, __unvisited_alt_14_stored_89, __frontier_0_est_90, __frontier_0_use_dense_84, ____frontier_0_alt_50_nnz_count_53_local_2517, ___frontier_0_alt_50_stored_91, ___frontier_0_alt_50_size_92, __frontier_0_to_sparse_93, __frontier_alt_3_size_8, __frontier_0_stored_9, _frontier_est_10, _frontier_use_dense_7, ___frontier_alt_3_nnz_count_6_local_2875, __frontier_alt_3_stored_11, __frontier_alt_3_size_12, _frontier_to_sparse_13, ___frontier_alt_3_nnz_count_6_local_3138, _nonempty_local_3348, _nonempty_local_3403, _unvisited_in_alt_49
    glam_args = (G, source, )
    nG0 = glam_size(G, 0)
    frontier = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, glam_buffer(fill(Bool(false), Int(nG0[])))), Int(nG0[]), glam_index_buffer(zeros(Int64, 2)), glam_buffer(zeros(Bool, Int(nG0[]))), glam_index_buffer(Int64[])))
    level = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, glam_buffer(fill(Int64(0), Int(nG0[])))), Int(nG0[])))
    unvisited = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, glam_buffer(fill(Bool(false), Int(nG0[])))), Int(nG0[])))
    nG0 = glam_release!(nG0, glam_args)
    _unvisited_nnz_count_17 = Finch.Tensor(Finch.ElementLevel(0, glam_buffer(fill(Int64(0), 1))))
    _unvisited_nnz_count_17 = glam_release!(_unvisited_nnz_count_17, glam_args)
    level_idx = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    nonempty = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _unvisited_nnz_count_17 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    __unvisited_nnz_count_17_local_116 = Finch.Scalar{0, Int64}(0)
    (G, frontier, level, level_idx, nonempty, unvisited, _unvisited_nnz_count_17, ) = kernel_539de6f12ac847b89aba7af0cd84474d(frontier, source, unvisited, G, level, level_idx, nonempty, _unvisited_nnz_count_17, __unvisited_nnz_count_17_local_116, finch_size(unvisited, 0))
    __unvisited_nnz_count_17_local_116 = glam_release!(__unvisited_nnz_count_17_local_116, glam_args)
    _init_arg_1 = glam_size(frontier, 0)
    _frontier_0 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, glam_buffer(fill(Bool(false), Int(_init_arg_1[])))), Int(_init_arg_1[]), glam_index_buffer(zeros(Int64, 2)), glam_buffer(zeros(Bool, Int(_init_arg_1[]))), glam_index_buffer(Int64[])))
    _init_arg_1 = glam_release!(_init_arg_1, glam_args)
    _init_arg_4 = glam_size(frontier, 0)
    _frontier_alt_3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, glam_buffer(fill(Bool(false), Int(_init_arg_4[])))), Int(_init_arg_4[])))
    _init_arg_4 = glam_release!(_init_arg_4, glam_args)
    __frontier_alt_3_nnz_count_6 = Finch.Tensor(Finch.ElementLevel(0, glam_buffer(fill(Int64(0), 1))))
    _frontier_in_dense_5 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    (_frontier_0, _frontier_alt_3, _frontier_in_dense_5, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_a5c038af8eb1445eb10a93fc260a1449(_frontier_0, _frontier_alt_3, G, frontier, level, level_idx, nonempty, unvisited, _frontier_in_dense_5)
    _init_arg_15 = glam_size(unvisited, 0)
    _unvisited_alt_14 = Finch.Tensor(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, glam_buffer(fill(Bool(false), Int(_init_arg_15[])))), Int(_init_arg_15[]), glam_index_buffer(zeros(Int64, 2)), glam_buffer(zeros(Bool, Int(_init_arg_15[]))), glam_index_buffer(Int64[])))
    _init_arg_15 = glam_release!(_init_arg_15, glam_args)
    _unvisited_in_dense_16 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    (_frontier_0, _frontier_alt_3, _frontier_in_dense_5, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_29ceab3c981e4ca1b25513dd4a4995a6(_frontier_0, _frontier_alt_3, _frontier_in_dense_5, _unvisited_alt_14, G, frontier, level, level_idx, nonempty, unvisited, _unvisited_in_dense_16)
    _init_arg_51 = glam_size(_frontier_0, 0)
    __frontier_0_alt_50 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, glam_buffer(fill(Bool(false), Int(_init_arg_51[])))), Int(_init_arg_51[])))
    _init_arg_51 = glam_release!(_init_arg_51, glam_args)
    ___frontier_0_alt_50_nnz_count_53 = Finch.Tensor(Finch.ElementLevel(0, glam_buffer(fill(Int64(0), 1))))
    __frontier_0_in_dense_52 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    (__frontier_0_alt_50, __frontier_0_in_dense_52, _frontier_0, _frontier_alt_3, _frontier_in_dense_5, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_3d0a4ff0c00b4649b96ec2947d4fc3b1(__frontier_0_alt_50, _frontier_0, _frontier_alt_3, _frontier_in_dense_5, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, nonempty, unvisited, __frontier_0_in_dense_52)
    _G_stored_57 = glam_dimension_size(G, 0)
    _G_stored_58 = glam_dimension_size(G, 1)
    _G_stored_67 = glam_dimension_size(G, 0)
    _G_stored_68 = glam_dimension_size(G, 1)
    _G_stored_77 = glam_dimension_size(G, 0)
    _G_stored_78 = glam_dimension_size(G, 1)
    _G_stored_87 = glam_dimension_size(G, 0)
    _G_stored_88 = glam_dimension_size(G, 1)
    while nonempty[]
        nonempty = glam_release!(nonempty, glam_args)
        __frontier_0_in_dense_52 = glam_release!(__frontier_0_in_dense_52, glam_args)
        if _frontier_in_dense_5[]
            _frontier_in_dense_5 = glam_release!(_frontier_in_dense_5, glam_args)
            _level_idx_local_255 = Finch.Scalar{0, Int64}(0)
            (__frontier_0_alt_50, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, ) = kernel_20e294fec5d2436b8a5a5d3a281b3c39(level, _frontier_alt_3, level_idx, __frontier_0_alt_50, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_0, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, unvisited, _level_idx_local_255, finch_size(level, 0))
            _level_idx_local_255 = glam_release!(_level_idx_local_255, glam_args)
            __frontier_alt_3_size_20 = glam_size(_frontier_alt_3, 0)
            if _unvisited_in_dense_16[]
                _unvisited_in_dense_16 = glam_release!(_unvisited_in_dense_16, glam_args)
                _unvisited_size_19 = glam_size(unvisited, 0)
                _unvisited_stored_21 = glam_nnz(unvisited, _unvisited_nnz_count_17, 0)
                _unvisited_est_22 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _unvisited_use_dense_18 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__frontier_0_alt_50, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_use_dense_18, G, frontier, level, level_idx, unvisited, ) = kernel_71898a62973b4d6d94f6fb25890ae702(_unvisited_stored_21, __frontier_alt_3_size_20, _unvisited_size_19, __frontier_0_alt_50, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, G, frontier, level, level_idx, unvisited, _unvisited_est_22, _unvisited_use_dense_18)
                __frontier_alt_3_size_20 = glam_release!(__frontier_alt_3_size_20, glam_args)
                _unvisited_est_22 = glam_release!(_unvisited_est_22, glam_args)
                _unvisited_size_19 = glam_release!(_unvisited_size_19, glam_args)
                _unvisited_stored_21 = glam_release!(_unvisited_stored_21, glam_args)
                if _unvisited_use_dense_18[]
                    _unvisited_nnz_delta_407 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    __unvisited_nnz_delta_407_local_457 = Finch.Scalar{0, Int64}(0)
                    (__frontier_0_alt_50, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, G, frontier, level, level_idx, unvisited, _unvisited_nnz_count_17, ) = kernel_a75a9db794e245488a51ab3476953282(unvisited, _frontier_alt_3, __frontier_0_alt_50, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_0, _unvisited_alt_14, G, frontier, level, level_idx, _unvisited_nnz_count_17, _unvisited_nnz_delta_407, __unvisited_nnz_delta_407_local_457, finch_size(unvisited, 0))
                    __unvisited_nnz_delta_407_local_457 = glam_release!(__unvisited_nnz_delta_407_local_457, glam_args)
                    _unvisited_nnz_delta_407 = glam_release!(_unvisited_nnz_delta_407, glam_args)
                    _unvisited_use_dense_18 = glam_release!(_unvisited_use_dense_18, glam_args)
                    _unvisited_stored_23 = glam_nnz(unvisited, _unvisited_nnz_count_17, 0)
                    _unvisited_size_24 = glam_size(unvisited, 0)
                    _unvisited_use_dense_18 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    _unvisited_to_sparse_25 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__frontier_0_alt_50, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_to_sparse_25, _unvisited_use_dense_18, G, frontier, level, level_idx, unvisited, ) = kernel_516d0a4f8e4e4a8a87178cd6a4cd21f5(_unvisited_stored_23, _unvisited_size_24, __frontier_0_alt_50, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, G, frontier, level, level_idx, unvisited, _unvisited_use_dense_18, _unvisited_to_sparse_25)
                    _unvisited_size_24 = glam_release!(_unvisited_size_24, glam_args)
                    _unvisited_stored_23 = glam_release!(_unvisited_stored_23, glam_args)
                    if _unvisited_to_sparse_25[]
                        _unvisited_to_sparse_25 = glam_release!(_unvisited_to_sparse_25, glam_args)
                        _unvisited_alt_14 = glam_release!(_unvisited_alt_14, glam_args)
                        _unvisited_alt_14 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(unvisited, 0), ))
                        (__frontier_0_alt_50, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_use_dense_18, G, frontier, level, level_idx, unvisited, ) = kernel_787944c211a948be9bb4d55a44ca7a8c(unvisited, __frontier_0_alt_50, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_use_dense_18, G, frontier, level, level_idx, _unvisited_alt_14, finch_size(unvisited, 0))
                    else
                        _unvisited_to_sparse_25 = glam_release!(_unvisited_to_sparse_25, glam_args)
                    end
                else
                    _unvisited_alt_14 = glam_release!(_unvisited_alt_14, glam_args)
                    _unvisited_alt_14 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(unvisited, 0), ))
                    (__frontier_0_alt_50, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_use_dense_18, G, frontier, level, level_idx, unvisited, ) = kernel_96dacbeacc084a838126f097f920e588(unvisited, _frontier_alt_3, __frontier_0_alt_50, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_0, _unvisited_use_dense_18, G, frontier, level, level_idx, _unvisited_alt_14, finch_size(unvisited, 0))
                end
            else
                _unvisited_in_dense_16 = glam_release!(_unvisited_in_dense_16, glam_args)
                _unvisited_size_26 = glam_size(unvisited, 0)
                __unvisited_alt_14_stored_27 = glam_dimension_size(_unvisited_alt_14, 0)
                _unvisited_est_28 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _unvisited_use_dense_18 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__frontier_0_alt_50, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_use_dense_18, G, frontier, level, level_idx, unvisited, ) = kernel_71898a62973b4d6d94f6fb25890ae702(__unvisited_alt_14_stored_27, __frontier_alt_3_size_20, _unvisited_size_26, __frontier_0_alt_50, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, G, frontier, level, level_idx, unvisited, _unvisited_est_28, _unvisited_use_dense_18)
                __frontier_alt_3_size_20 = glam_release!(__frontier_alt_3_size_20, glam_args)
                __unvisited_alt_14_stored_27 = glam_release!(__unvisited_alt_14_stored_27, glam_args)
                _unvisited_est_28 = glam_release!(_unvisited_est_28, glam_args)
                _unvisited_size_26 = glam_release!(_unvisited_size_26, glam_args)
                if _unvisited_use_dense_18[]
                    _unvisited_nnz_count_17 = glam_release!(_unvisited_nnz_count_17, glam_args)
                    unvisited = glam_release!(unvisited, glam_args)
                    unvisited = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_unvisited_alt_14, 0), ))
                    _unvisited_nnz_count_17 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    __unvisited_nnz_count_17_local_702 = Finch.Scalar{0, Int64}(0)
                    (__frontier_0_alt_50, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, G, frontier, level, level_idx, unvisited, _unvisited_nnz_count_17, ) = kernel_60a2acf2cdb44824a9d5a0fc6494b36a(_unvisited_alt_14, _frontier_alt_3, __frontier_0_alt_50, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_0, G, frontier, level, level_idx, unvisited, _unvisited_nnz_count_17, __unvisited_nnz_count_17_local_702, finch_size(_unvisited_alt_14, 0))
                    __unvisited_nnz_count_17_local_702 = glam_release!(__unvisited_nnz_count_17_local_702, glam_args)
                    _unvisited_use_dense_18 = glam_release!(_unvisited_use_dense_18, glam_args)
                    _unvisited_stored_29 = glam_nnz(unvisited, _unvisited_nnz_count_17, 0)
                    _unvisited_size_30 = glam_size(unvisited, 0)
                    _unvisited_use_dense_18 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    _unvisited_to_sparse_31 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__frontier_0_alt_50, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_to_sparse_31, _unvisited_use_dense_18, G, frontier, level, level_idx, unvisited, ) = kernel_516d0a4f8e4e4a8a87178cd6a4cd21f5(_unvisited_stored_29, _unvisited_size_30, __frontier_0_alt_50, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, G, frontier, level, level_idx, unvisited, _unvisited_use_dense_18, _unvisited_to_sparse_31)
                    _unvisited_size_30 = glam_release!(_unvisited_size_30, glam_args)
                    _unvisited_stored_29 = glam_release!(_unvisited_stored_29, glam_args)
                    if _unvisited_to_sparse_31[]
                        _unvisited_to_sparse_31 = glam_release!(_unvisited_to_sparse_31, glam_args)
                        _unvisited_alt_14 = glam_release!(_unvisited_alt_14, glam_args)
                        _unvisited_alt_14 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(unvisited, 0), ))
                        (__frontier_0_alt_50, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_use_dense_18, G, frontier, level, level_idx, unvisited, ) = kernel_787944c211a948be9bb4d55a44ca7a8c(unvisited, __frontier_0_alt_50, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_use_dense_18, G, frontier, level, level_idx, _unvisited_alt_14, finch_size(unvisited, 0))
                    else
                        _unvisited_to_sparse_31 = glam_release!(_unvisited_to_sparse_31, glam_args)
                    end
                else
                    (__frontier_0_alt_50, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_use_dense_18, G, frontier, level, level_idx, unvisited, ) = kernel_146a458ec1034c5bba9109183807bb2d(_unvisited_alt_14, _frontier_alt_3, __frontier_0_alt_50, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_0, _unvisited_use_dense_18, G, frontier, level, level_idx, unvisited, finch_size(_unvisited_alt_14, 0))
                end
            end
            _unvisited_in_dense_16 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__frontier_0_alt_50, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_in_dense_16, _unvisited_use_dense_18, G, frontier, level, level_idx, unvisited, ) = kernel_a1d3fa95f4ab4908a9ff6f96ef45e183(_unvisited_use_dense_18, __frontier_0_alt_50, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, G, frontier, level, level_idx, unvisited, _unvisited_in_dense_16)
            if _unvisited_use_dense_18[]
                _unvisited_use_dense_18 = glam_release!(_unvisited_use_dense_18, glam_args)
                ___frontier_0_alt_50_size_55 = glam_size(__frontier_0_alt_50, 0)
                __frontier_alt_3_stored_56 = glam_nnz(_frontier_alt_3, __frontier_alt_3_nnz_count_6, 0)
                _unvisited_stored_59 = glam_nnz(unvisited, _unvisited_nnz_count_17, 0)
                __frontier_0_est_60 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __frontier_0_use_dense_54 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__frontier_0_alt_50, __frontier_0_use_dense_54, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, ) = kernel_bc5fa5d20044433da56794e7db533f85(__frontier_alt_3_stored_56, _G_stored_57, _G_stored_58, _unvisited_stored_59, ___frontier_0_alt_50_size_55, __frontier_0_alt_50, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, __frontier_0_est_60, __frontier_0_use_dense_54)
                ___frontier_0_alt_50_size_55 = glam_release!(___frontier_0_alt_50_size_55, glam_args)
                __frontier_0_est_60 = glam_release!(__frontier_0_est_60, glam_args)
                __frontier_alt_3_stored_56 = glam_release!(__frontier_alt_3_stored_56, glam_args)
                _unvisited_stored_59 = glam_release!(_unvisited_stored_59, glam_args)
                if __frontier_0_use_dense_54[]
                    ___frontier_0_alt_50_nnz_count_53 = glam_release!(___frontier_0_alt_50_nnz_count_53, glam_args)
                    __frontier_0_alt_50 = glam_release!(__frontier_0_alt_50, glam_args)
                    __frontier_0_alt_50 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(G, 1), ))
                    ___frontier_0_alt_50_nnz_count_53 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    ____frontier_0_alt_50_nnz_count_53_local_953 = Finch.Scalar{0, Int64}(0)
                    (__frontier_0_alt_50, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, ___frontier_0_alt_50_nnz_count_53, ) = kernel_f4506924d89745fc8ab292b6e5018c5d(_frontier_alt_3, G, unvisited, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_0, _unvisited_alt_14, _unvisited_in_dense_16, frontier, level, level_idx, __frontier_0_alt_50, ___frontier_0_alt_50_nnz_count_53, ____frontier_0_alt_50_nnz_count_53_local_953, finch_size(_frontier_alt_3, 0), finch_size(G, 1))
                    ____frontier_0_alt_50_nnz_count_53_local_953 = glam_release!(____frontier_0_alt_50_nnz_count_53_local_953, glam_args)
                    __frontier_0_use_dense_54 = glam_release!(__frontier_0_use_dense_54, glam_args)
                    ___frontier_0_alt_50_stored_61 = glam_nnz(__frontier_0_alt_50, ___frontier_0_alt_50_nnz_count_53, 0)
                    ___frontier_0_alt_50_size_62 = glam_size(__frontier_0_alt_50, 0)
                    __frontier_0_use_dense_54 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __frontier_0_to_sparse_63 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__frontier_0_alt_50, __frontier_0_to_sparse_63, __frontier_0_use_dense_54, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, ) = kernel_6b034ee655d44c5ea85f872523d3bd7c(___frontier_0_alt_50_stored_61, ___frontier_0_alt_50_size_62, __frontier_0_alt_50, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, __frontier_0_use_dense_54, __frontier_0_to_sparse_63)
                    ___frontier_0_alt_50_size_62 = glam_release!(___frontier_0_alt_50_size_62, glam_args)
                    ___frontier_0_alt_50_stored_61 = glam_release!(___frontier_0_alt_50_stored_61, glam_args)
                    if __frontier_0_to_sparse_63[]
                        __frontier_0_to_sparse_63 = glam_release!(__frontier_0_to_sparse_63, glam_args)
                        _frontier_0 = glam_release!(_frontier_0, glam_args)
                        _frontier_0 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_0_alt_50, 0), ))
                        (__frontier_0_alt_50, __frontier_0_use_dense_54, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, ) = kernel_98e70fb1bc484e43b4056ba1325f5bd8(__frontier_0_alt_50, __frontier_0_use_dense_54, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_alt_3, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, _frontier_0, finch_size(__frontier_0_alt_50, 0))
                    else
                        __frontier_0_to_sparse_63 = glam_release!(__frontier_0_to_sparse_63, glam_args)
                    end
                else
                    _frontier_0 = glam_release!(_frontier_0, glam_args)
                    _frontier_0 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(G, 1), ))
                    (__frontier_0_alt_50, __frontier_0_use_dense_54, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, ) = kernel_a8c8b62f7b714b7b8e21eab13fc04267(_frontier_alt_3, G, unvisited, __frontier_0_alt_50, __frontier_0_use_dense_54, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _unvisited_alt_14, _unvisited_in_dense_16, frontier, level, level_idx, _frontier_0, finch_size(_frontier_alt_3, 0), finch_size(G, 1))
                end
                __frontier_0_in_dense_52 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__frontier_0_alt_50, __frontier_0_in_dense_52, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, ) = kernel_0fffa6eb794a4209b14772e6a1fc83fc(__frontier_0_use_dense_54, __frontier_0_alt_50, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, __frontier_0_in_dense_52)
                __frontier_0_use_dense_54 = glam_release!(__frontier_0_use_dense_54, glam_args)
            else
                _unvisited_use_dense_18 = glam_release!(_unvisited_use_dense_18, glam_args)
                ___frontier_0_alt_50_size_65 = glam_size(__frontier_0_alt_50, 0)
                __frontier_alt_3_stored_66 = glam_nnz(_frontier_alt_3, __frontier_alt_3_nnz_count_6, 0)
                __unvisited_alt_14_stored_69 = glam_dimension_size(_unvisited_alt_14, 0)
                __frontier_0_est_70 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __frontier_0_use_dense_64 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__frontier_0_alt_50, __frontier_0_use_dense_64, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, ) = kernel_13b299897c7a4697924df08e1c3a20df(__frontier_alt_3_stored_66, _G_stored_67, _G_stored_68, __unvisited_alt_14_stored_69, ___frontier_0_alt_50_size_65, __frontier_0_alt_50, _G_stored_57, _G_stored_58, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, __frontier_0_est_70, __frontier_0_use_dense_64)
                ___frontier_0_alt_50_size_65 = glam_release!(___frontier_0_alt_50_size_65, glam_args)
                __frontier_0_est_70 = glam_release!(__frontier_0_est_70, glam_args)
                __frontier_alt_3_stored_66 = glam_release!(__frontier_alt_3_stored_66, glam_args)
                __unvisited_alt_14_stored_69 = glam_release!(__unvisited_alt_14_stored_69, glam_args)
                if __frontier_0_use_dense_64[]
                    ___frontier_0_alt_50_nnz_count_53 = glam_release!(___frontier_0_alt_50_nnz_count_53, glam_args)
                    __frontier_0_alt_50 = glam_release!(__frontier_0_alt_50, glam_args)
                    __frontier_0_alt_50 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(G, 1), ))
                    ___frontier_0_alt_50_nnz_count_53 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    ____frontier_0_alt_50_nnz_count_53_local_1260 = Finch.Scalar{0, Int64}(0)
                    (__frontier_0_alt_50, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, ___frontier_0_alt_50_nnz_count_53, ) = kernel_f6742819e2f6466f95ce4376677619f0(_frontier_alt_3, G, _unvisited_alt_14, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_0, _unvisited_in_dense_16, frontier, level, level_idx, unvisited, __frontier_0_alt_50, ___frontier_0_alt_50_nnz_count_53, ____frontier_0_alt_50_nnz_count_53_local_1260, finch_size(_frontier_alt_3, 0), finch_size(G, 1))
                    ____frontier_0_alt_50_nnz_count_53_local_1260 = glam_release!(____frontier_0_alt_50_nnz_count_53_local_1260, glam_args)
                    __frontier_0_use_dense_64 = glam_release!(__frontier_0_use_dense_64, glam_args)
                    ___frontier_0_alt_50_stored_71 = glam_nnz(__frontier_0_alt_50, ___frontier_0_alt_50_nnz_count_53, 0)
                    ___frontier_0_alt_50_size_72 = glam_size(__frontier_0_alt_50, 0)
                    __frontier_0_use_dense_64 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __frontier_0_to_sparse_73 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__frontier_0_alt_50, __frontier_0_to_sparse_73, __frontier_0_use_dense_64, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, ) = kernel_6b034ee655d44c5ea85f872523d3bd7c(___frontier_0_alt_50_stored_71, ___frontier_0_alt_50_size_72, __frontier_0_alt_50, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, __frontier_0_use_dense_64, __frontier_0_to_sparse_73)
                    ___frontier_0_alt_50_size_72 = glam_release!(___frontier_0_alt_50_size_72, glam_args)
                    ___frontier_0_alt_50_stored_71 = glam_release!(___frontier_0_alt_50_stored_71, glam_args)
                    if __frontier_0_to_sparse_73[]
                        __frontier_0_to_sparse_73 = glam_release!(__frontier_0_to_sparse_73, glam_args)
                        _frontier_0 = glam_release!(_frontier_0, glam_args)
                        _frontier_0 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_0_alt_50, 0), ))
                        (__frontier_0_alt_50, __frontier_0_use_dense_64, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, ) = kernel_98e70fb1bc484e43b4056ba1325f5bd8(__frontier_0_alt_50, __frontier_0_use_dense_64, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_alt_3, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, _frontier_0, finch_size(__frontier_0_alt_50, 0))
                    else
                        __frontier_0_to_sparse_73 = glam_release!(__frontier_0_to_sparse_73, glam_args)
                    end
                else
                    _frontier_0 = glam_release!(_frontier_0, glam_args)
                    _frontier_0 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(G, 1), ))
                    (__frontier_0_alt_50, __frontier_0_use_dense_64, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, ) = kernel_0b83a9f96ba044fcaf0a3b70e1efab6f(_frontier_alt_3, G, _unvisited_alt_14, __frontier_0_alt_50, __frontier_0_use_dense_64, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _unvisited_in_dense_16, frontier, level, level_idx, unvisited, _frontier_0, finch_size(_frontier_alt_3, 0), finch_size(G, 1))
                end
                __frontier_0_in_dense_52 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__frontier_0_alt_50, __frontier_0_in_dense_52, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, ) = kernel_0fffa6eb794a4209b14772e6a1fc83fc(__frontier_0_use_dense_64, __frontier_0_alt_50, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, __frontier_0_in_dense_52)
                __frontier_0_use_dense_64 = glam_release!(__frontier_0_use_dense_64, glam_args)
            end
        else
            _frontier_in_dense_5 = glam_release!(_frontier_in_dense_5, glam_args)
            _level_idx_local_304 = Finch.Scalar{0, Int64}(0)
            (__frontier_0_alt_50, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, ) = kernel_2dc984ebc0874d549cfde3b84b83f472(level, frontier, level_idx, __frontier_0_alt_50, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_in_dense_16, G, unvisited, _level_idx_local_304, finch_size(level, 0))
            _level_idx_local_304 = glam_release!(_level_idx_local_304, glam_args)
            _frontier_size_34 = glam_size(frontier, 0)
            _frontier_stored_35 = glam_dimension_size(frontier, 0)
            if _unvisited_in_dense_16[]
                _unvisited_in_dense_16 = glam_release!(_unvisited_in_dense_16, glam_args)
                _unvisited_size_33 = glam_size(unvisited, 0)
                _frontier_negated_36 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_0_alt_50, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_0, _frontier_alt_3, _frontier_negated_36, _unvisited_alt_14, _unvisited_size_33, G, frontier, level, level_idx, unvisited, ) = kernel_145426f2eb9d4d0ab856359b334d95c9(_frontier_size_34, _frontier_stored_35, __frontier_0_alt_50, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_size_33, G, frontier, level, level_idx, unvisited, _frontier_negated_36)
                _frontier_size_34 = glam_release!(_frontier_size_34, glam_args)
                _frontier_stored_35 = glam_release!(_frontier_stored_35, glam_args)
                _unvisited_stored_37 = glam_nnz(unvisited, _unvisited_nnz_count_17, 0)
                _unvisited_est_38 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _unvisited_use_dense_32 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__frontier_0_alt_50, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_use_dense_32, G, frontier, level, level_idx, unvisited, ) = kernel_b4712df5c2294ae3bff251f19f52a145(_unvisited_stored_37, _frontier_negated_36, _unvisited_size_33, __frontier_0_alt_50, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, G, frontier, level, level_idx, unvisited, _unvisited_est_38, _unvisited_use_dense_32)
                _frontier_negated_36 = glam_release!(_frontier_negated_36, glam_args)
                _unvisited_est_38 = glam_release!(_unvisited_est_38, glam_args)
                _unvisited_size_33 = glam_release!(_unvisited_size_33, glam_args)
                _unvisited_stored_37 = glam_release!(_unvisited_stored_37, glam_args)
                if _unvisited_use_dense_32[]
                    _unvisited_nnz_delta_1613 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    __unvisited_nnz_delta_1613_local_1663 = Finch.Scalar{0, Int64}(0)
                    (__frontier_0_alt_50, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, G, frontier, level, level_idx, unvisited, _unvisited_nnz_count_17, ) = kernel_17dcb46c7b11496ba135e06bb809a7f2(unvisited, frontier, __frontier_0_alt_50, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, G, level, level_idx, _unvisited_nnz_count_17, _unvisited_nnz_delta_1613, __unvisited_nnz_delta_1613_local_1663, finch_size(unvisited, 0))
                    __unvisited_nnz_delta_1613_local_1663 = glam_release!(__unvisited_nnz_delta_1613_local_1663, glam_args)
                    _unvisited_nnz_delta_1613 = glam_release!(_unvisited_nnz_delta_1613, glam_args)
                    _unvisited_use_dense_32 = glam_release!(_unvisited_use_dense_32, glam_args)
                    _unvisited_stored_39 = glam_nnz(unvisited, _unvisited_nnz_count_17, 0)
                    _unvisited_size_40 = glam_size(unvisited, 0)
                    _unvisited_use_dense_32 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    _unvisited_to_sparse_41 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__frontier_0_alt_50, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_to_sparse_41, _unvisited_use_dense_32, G, frontier, level, level_idx, unvisited, ) = kernel_516d0a4f8e4e4a8a87178cd6a4cd21f5(_unvisited_stored_39, _unvisited_size_40, __frontier_0_alt_50, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, G, frontier, level, level_idx, unvisited, _unvisited_use_dense_32, _unvisited_to_sparse_41)
                    _unvisited_size_40 = glam_release!(_unvisited_size_40, glam_args)
                    _unvisited_stored_39 = glam_release!(_unvisited_stored_39, glam_args)
                    if _unvisited_to_sparse_41[]
                        _unvisited_to_sparse_41 = glam_release!(_unvisited_to_sparse_41, glam_args)
                        _unvisited_alt_14 = glam_release!(_unvisited_alt_14, glam_args)
                        _unvisited_alt_14 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(unvisited, 0), ))
                        (__frontier_0_alt_50, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_use_dense_32, G, frontier, level, level_idx, unvisited, ) = kernel_787944c211a948be9bb4d55a44ca7a8c(unvisited, __frontier_0_alt_50, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_use_dense_32, G, frontier, level, level_idx, _unvisited_alt_14, finch_size(unvisited, 0))
                    else
                        _unvisited_to_sparse_41 = glam_release!(_unvisited_to_sparse_41, glam_args)
                    end
                else
                    _unvisited_alt_14 = glam_release!(_unvisited_alt_14, glam_args)
                    _unvisited_alt_14 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(unvisited, 0), ))
                    (__frontier_0_alt_50, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_use_dense_32, G, frontier, level, level_idx, unvisited, ) = kernel_14bf555e235149e498c66a1adebe44e7(unvisited, frontier, __frontier_0_alt_50, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_use_dense_32, G, level, level_idx, _unvisited_alt_14, finch_size(unvisited, 0))
                end
            else
                _unvisited_in_dense_16 = glam_release!(_unvisited_in_dense_16, glam_args)
                _unvisited_size_42 = glam_size(unvisited, 0)
                _frontier_negated_43 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_0_alt_50, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_0, _frontier_alt_3, _frontier_negated_43, _unvisited_alt_14, _unvisited_size_42, G, frontier, level, level_idx, unvisited, ) = kernel_145426f2eb9d4d0ab856359b334d95c9(_frontier_size_34, _frontier_stored_35, __frontier_0_alt_50, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_size_42, G, frontier, level, level_idx, unvisited, _frontier_negated_43)
                _frontier_size_34 = glam_release!(_frontier_size_34, glam_args)
                _frontier_stored_35 = glam_release!(_frontier_stored_35, glam_args)
                __unvisited_alt_14_stored_44 = glam_dimension_size(_unvisited_alt_14, 0)
                _unvisited_est_45 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _unvisited_use_dense_32 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__frontier_0_alt_50, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_use_dense_32, G, frontier, level, level_idx, unvisited, ) = kernel_b4712df5c2294ae3bff251f19f52a145(__unvisited_alt_14_stored_44, _frontier_negated_43, _unvisited_size_42, __frontier_0_alt_50, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, G, frontier, level, level_idx, unvisited, _unvisited_est_45, _unvisited_use_dense_32)
                __unvisited_alt_14_stored_44 = glam_release!(__unvisited_alt_14_stored_44, glam_args)
                _frontier_negated_43 = glam_release!(_frontier_negated_43, glam_args)
                _unvisited_est_45 = glam_release!(_unvisited_est_45, glam_args)
                _unvisited_size_42 = glam_release!(_unvisited_size_42, glam_args)
                if _unvisited_use_dense_32[]
                    _unvisited_nnz_count_17 = glam_release!(_unvisited_nnz_count_17, glam_args)
                    unvisited = glam_release!(unvisited, glam_args)
                    unvisited = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_unvisited_alt_14, 0), ))
                    _unvisited_nnz_count_17 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    __unvisited_nnz_count_17_local_1959 = Finch.Scalar{0, Int64}(0)
                    (__frontier_0_alt_50, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, G, frontier, level, level_idx, unvisited, _unvisited_nnz_count_17, ) = kernel_96cc08bcf4234b339bc6721ae1fec00f(_unvisited_alt_14, frontier, __frontier_0_alt_50, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_0, _frontier_alt_3, G, level, level_idx, unvisited, _unvisited_nnz_count_17, __unvisited_nnz_count_17_local_1959, finch_size(_unvisited_alt_14, 0))
                    __unvisited_nnz_count_17_local_1959 = glam_release!(__unvisited_nnz_count_17_local_1959, glam_args)
                    _unvisited_use_dense_32 = glam_release!(_unvisited_use_dense_32, glam_args)
                    _unvisited_stored_46 = glam_nnz(unvisited, _unvisited_nnz_count_17, 0)
                    _unvisited_size_47 = glam_size(unvisited, 0)
                    _unvisited_use_dense_32 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    _unvisited_to_sparse_48 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__frontier_0_alt_50, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_to_sparse_48, _unvisited_use_dense_32, G, frontier, level, level_idx, unvisited, ) = kernel_516d0a4f8e4e4a8a87178cd6a4cd21f5(_unvisited_stored_46, _unvisited_size_47, __frontier_0_alt_50, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, G, frontier, level, level_idx, unvisited, _unvisited_use_dense_32, _unvisited_to_sparse_48)
                    _unvisited_size_47 = glam_release!(_unvisited_size_47, glam_args)
                    _unvisited_stored_46 = glam_release!(_unvisited_stored_46, glam_args)
                    if _unvisited_to_sparse_48[]
                        _unvisited_to_sparse_48 = glam_release!(_unvisited_to_sparse_48, glam_args)
                        _unvisited_alt_14 = glam_release!(_unvisited_alt_14, glam_args)
                        _unvisited_alt_14 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(unvisited, 0), ))
                        (__frontier_0_alt_50, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_use_dense_32, G, frontier, level, level_idx, unvisited, ) = kernel_787944c211a948be9bb4d55a44ca7a8c(unvisited, __frontier_0_alt_50, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_use_dense_32, G, frontier, level, level_idx, _unvisited_alt_14, finch_size(unvisited, 0))
                    else
                        _unvisited_to_sparse_48 = glam_release!(_unvisited_to_sparse_48, glam_args)
                    end
                else
                    (__frontier_0_alt_50, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_use_dense_32, G, frontier, level, level_idx, unvisited, ) = kernel_a5f0560ba0b14ad290ec0132cec671fe(_unvisited_alt_14, frontier, __frontier_0_alt_50, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_use_dense_32, G, level, level_idx, unvisited, finch_size(_unvisited_alt_14, 0))
                end
            end
            _unvisited_in_dense_16 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__frontier_0_alt_50, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_in_dense_16, _unvisited_use_dense_32, G, frontier, level, level_idx, unvisited, ) = kernel_a1d3fa95f4ab4908a9ff6f96ef45e183(_unvisited_use_dense_32, __frontier_0_alt_50, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, G, frontier, level, level_idx, unvisited, _unvisited_in_dense_16)
            if _unvisited_use_dense_32[]
                _unvisited_use_dense_32 = glam_release!(_unvisited_use_dense_32, glam_args)
                ___frontier_0_alt_50_size_75 = glam_size(__frontier_0_alt_50, 0)
                _frontier_stored_76 = glam_dimension_size(frontier, 0)
                _unvisited_stored_79 = glam_nnz(unvisited, _unvisited_nnz_count_17, 0)
                __frontier_0_est_80 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __frontier_0_use_dense_74 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__frontier_0_alt_50, __frontier_0_use_dense_74, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, ) = kernel_06f37f861de14f4baf941ce59825f057(_frontier_stored_76, _G_stored_77, _G_stored_78, _unvisited_stored_79, ___frontier_0_alt_50_size_75, __frontier_0_alt_50, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_87, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, __frontier_0_est_80, __frontier_0_use_dense_74)
                ___frontier_0_alt_50_size_75 = glam_release!(___frontier_0_alt_50_size_75, glam_args)
                __frontier_0_est_80 = glam_release!(__frontier_0_est_80, glam_args)
                _frontier_stored_76 = glam_release!(_frontier_stored_76, glam_args)
                _unvisited_stored_79 = glam_release!(_unvisited_stored_79, glam_args)
                if __frontier_0_use_dense_74[]
                    ___frontier_0_alt_50_nnz_count_53 = glam_release!(___frontier_0_alt_50_nnz_count_53, glam_args)
                    __frontier_0_alt_50 = glam_release!(__frontier_0_alt_50, glam_args)
                    __frontier_0_alt_50 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(G, 1), ))
                    ___frontier_0_alt_50_nnz_count_53 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    ____frontier_0_alt_50_nnz_count_53_local_2210 = Finch.Scalar{0, Int64}(0)
                    (__frontier_0_alt_50, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, ___frontier_0_alt_50_nnz_count_53, ) = kernel_745e75ae9a3c4b60be156732cbd8e7a6(frontier, G, unvisited, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_in_dense_16, level, level_idx, __frontier_0_alt_50, ___frontier_0_alt_50_nnz_count_53, ____frontier_0_alt_50_nnz_count_53_local_2210, finch_size(frontier, 0), finch_size(G, 1))
                    ____frontier_0_alt_50_nnz_count_53_local_2210 = glam_release!(____frontier_0_alt_50_nnz_count_53_local_2210, glam_args)
                    __frontier_0_use_dense_74 = glam_release!(__frontier_0_use_dense_74, glam_args)
                    ___frontier_0_alt_50_stored_81 = glam_nnz(__frontier_0_alt_50, ___frontier_0_alt_50_nnz_count_53, 0)
                    ___frontier_0_alt_50_size_82 = glam_size(__frontier_0_alt_50, 0)
                    __frontier_0_use_dense_74 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __frontier_0_to_sparse_83 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__frontier_0_alt_50, __frontier_0_to_sparse_83, __frontier_0_use_dense_74, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, ) = kernel_6b034ee655d44c5ea85f872523d3bd7c(___frontier_0_alt_50_stored_81, ___frontier_0_alt_50_size_82, __frontier_0_alt_50, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, __frontier_0_use_dense_74, __frontier_0_to_sparse_83)
                    ___frontier_0_alt_50_size_82 = glam_release!(___frontier_0_alt_50_size_82, glam_args)
                    ___frontier_0_alt_50_stored_81 = glam_release!(___frontier_0_alt_50_stored_81, glam_args)
                    if __frontier_0_to_sparse_83[]
                        __frontier_0_to_sparse_83 = glam_release!(__frontier_0_to_sparse_83, glam_args)
                        _frontier_0 = glam_release!(_frontier_0, glam_args)
                        _frontier_0 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_0_alt_50, 0), ))
                        (__frontier_0_alt_50, __frontier_0_use_dense_74, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, ) = kernel_98e70fb1bc484e43b4056ba1325f5bd8(__frontier_0_alt_50, __frontier_0_use_dense_74, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_alt_3, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, _frontier_0, finch_size(__frontier_0_alt_50, 0))
                    else
                        __frontier_0_to_sparse_83 = glam_release!(__frontier_0_to_sparse_83, glam_args)
                    end
                else
                    _frontier_0 = glam_release!(_frontier_0, glam_args)
                    _frontier_0 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(G, 1), ))
                    (__frontier_0_alt_50, __frontier_0_use_dense_74, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, ) = kernel_2d79696149fc498d9f9ce8b754e71e76(frontier, G, unvisited, __frontier_0_alt_50, __frontier_0_use_dense_74, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_alt_3, _unvisited_alt_14, _unvisited_in_dense_16, level, level_idx, _frontier_0, finch_size(frontier, 0), finch_size(G, 1))
                end
                __frontier_0_in_dense_52 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__frontier_0_alt_50, __frontier_0_in_dense_52, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, ) = kernel_0fffa6eb794a4209b14772e6a1fc83fc(__frontier_0_use_dense_74, __frontier_0_alt_50, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, __frontier_0_in_dense_52)
                __frontier_0_use_dense_74 = glam_release!(__frontier_0_use_dense_74, glam_args)
            else
                _unvisited_use_dense_32 = glam_release!(_unvisited_use_dense_32, glam_args)
                ___frontier_0_alt_50_size_85 = glam_size(__frontier_0_alt_50, 0)
                _frontier_stored_86 = glam_dimension_size(frontier, 0)
                __unvisited_alt_14_stored_89 = glam_dimension_size(_unvisited_alt_14, 0)
                __frontier_0_est_90 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __frontier_0_use_dense_84 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__frontier_0_alt_50, __frontier_0_use_dense_84, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, ) = kernel_1442555293ea44228e197ec877cea638(_frontier_stored_86, _G_stored_87, _G_stored_88, __unvisited_alt_14_stored_89, ___frontier_0_alt_50_size_85, __frontier_0_alt_50, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, __frontier_0_est_90, __frontier_0_use_dense_84)
                ___frontier_0_alt_50_size_85 = glam_release!(___frontier_0_alt_50_size_85, glam_args)
                __frontier_0_est_90 = glam_release!(__frontier_0_est_90, glam_args)
                __unvisited_alt_14_stored_89 = glam_release!(__unvisited_alt_14_stored_89, glam_args)
                _frontier_stored_86 = glam_release!(_frontier_stored_86, glam_args)
                if __frontier_0_use_dense_84[]
                    ___frontier_0_alt_50_nnz_count_53 = glam_release!(___frontier_0_alt_50_nnz_count_53, glam_args)
                    __frontier_0_alt_50 = glam_release!(__frontier_0_alt_50, glam_args)
                    __frontier_0_alt_50 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(G, 1), ))
                    ___frontier_0_alt_50_nnz_count_53 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    ____frontier_0_alt_50_nnz_count_53_local_2517 = Finch.Scalar{0, Int64}(0)
                    (__frontier_0_alt_50, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, ___frontier_0_alt_50_nnz_count_53, ) = kernel_e6452e363ff74086b85f5cfa8533da3b(frontier, G, _unvisited_alt_14, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_in_dense_16, level, level_idx, unvisited, __frontier_0_alt_50, ___frontier_0_alt_50_nnz_count_53, ____frontier_0_alt_50_nnz_count_53_local_2517, finch_size(frontier, 0), finch_size(G, 1))
                    ____frontier_0_alt_50_nnz_count_53_local_2517 = glam_release!(____frontier_0_alt_50_nnz_count_53_local_2517, glam_args)
                    __frontier_0_use_dense_84 = glam_release!(__frontier_0_use_dense_84, glam_args)
                    ___frontier_0_alt_50_stored_91 = glam_nnz(__frontier_0_alt_50, ___frontier_0_alt_50_nnz_count_53, 0)
                    ___frontier_0_alt_50_size_92 = glam_size(__frontier_0_alt_50, 0)
                    __frontier_0_use_dense_84 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __frontier_0_to_sparse_93 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__frontier_0_alt_50, __frontier_0_to_sparse_93, __frontier_0_use_dense_84, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, ) = kernel_6b034ee655d44c5ea85f872523d3bd7c(___frontier_0_alt_50_stored_91, ___frontier_0_alt_50_size_92, __frontier_0_alt_50, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, __frontier_0_use_dense_84, __frontier_0_to_sparse_93)
                    ___frontier_0_alt_50_size_92 = glam_release!(___frontier_0_alt_50_size_92, glam_args)
                    ___frontier_0_alt_50_stored_91 = glam_release!(___frontier_0_alt_50_stored_91, glam_args)
                    if __frontier_0_to_sparse_93[]
                        __frontier_0_to_sparse_93 = glam_release!(__frontier_0_to_sparse_93, glam_args)
                        _frontier_0 = glam_release!(_frontier_0, glam_args)
                        _frontier_0 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_0_alt_50, 0), ))
                        (__frontier_0_alt_50, __frontier_0_use_dense_84, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, ) = kernel_98e70fb1bc484e43b4056ba1325f5bd8(__frontier_0_alt_50, __frontier_0_use_dense_84, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_alt_3, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, _frontier_0, finch_size(__frontier_0_alt_50, 0))
                    else
                        __frontier_0_to_sparse_93 = glam_release!(__frontier_0_to_sparse_93, glam_args)
                    end
                else
                    _frontier_0 = glam_release!(_frontier_0, glam_args)
                    _frontier_0 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(G, 1), ))
                    (__frontier_0_alt_50, __frontier_0_use_dense_84, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, ) = kernel_e2273aa6d818496baa595ca65fc1af53(frontier, G, _unvisited_alt_14, __frontier_0_alt_50, __frontier_0_use_dense_84, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_alt_3, _unvisited_in_dense_16, level, level_idx, unvisited, _frontier_0, finch_size(frontier, 0), finch_size(G, 1))
                end
                __frontier_0_in_dense_52 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__frontier_0_alt_50, __frontier_0_in_dense_52, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, ) = kernel_0fffa6eb794a4209b14772e6a1fc83fc(__frontier_0_use_dense_84, __frontier_0_alt_50, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, __frontier_0_in_dense_52)
                __frontier_0_use_dense_84 = glam_release!(__frontier_0_use_dense_84, glam_args)
            end
        end
        __frontier_alt_3_size_8 = glam_size(_frontier_alt_3, 0)
        if __frontier_0_in_dense_52[]
            __frontier_0_stored_9 = glam_nnz(__frontier_0_alt_50, ___frontier_0_alt_50_nnz_count_53, 0)
            _frontier_est_10 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _frontier_use_dense_7 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__frontier_0_alt_50, __frontier_0_in_dense_52, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_0, _frontier_alt_3, _frontier_use_dense_7, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, ) = kernel_509a0b3c1a344cec835bf7b9fac1ed09(__frontier_0_stored_9, __frontier_alt_3_size_8, __frontier_0_alt_50, __frontier_0_in_dense_52, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, _frontier_est_10, _frontier_use_dense_7)
            __frontier_0_stored_9 = glam_release!(__frontier_0_stored_9, glam_args)
            __frontier_alt_3_size_8 = glam_release!(__frontier_alt_3_size_8, glam_args)
            _frontier_est_10 = glam_release!(_frontier_est_10, glam_args)
            if _frontier_use_dense_7[]
                __frontier_alt_3_nnz_count_6 = glam_release!(__frontier_alt_3_nnz_count_6, glam_args)
                _frontier_alt_3 = glam_release!(_frontier_alt_3, glam_args)
                _frontier_alt_3 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(__frontier_0_alt_50, 0), ))
                __frontier_alt_3_nnz_count_6 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                ___frontier_alt_3_nnz_count_6_local_2875 = Finch.Scalar{0, Int64}(0)
                (__frontier_0_alt_50, __frontier_0_in_dense_52, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, __frontier_alt_3_nnz_count_6, ) = kernel_3760a43c665e4d46a5c1e551d2ab4636(__frontier_0_alt_50, __frontier_0_in_dense_52, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_0, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, _frontier_alt_3, __frontier_alt_3_nnz_count_6, ___frontier_alt_3_nnz_count_6_local_2875, finch_size(__frontier_0_alt_50, 0))
                ___frontier_alt_3_nnz_count_6_local_2875 = glam_release!(___frontier_alt_3_nnz_count_6_local_2875, glam_args)
                _frontier_use_dense_7 = glam_release!(_frontier_use_dense_7, glam_args)
                __frontier_alt_3_stored_11 = glam_nnz(_frontier_alt_3, __frontier_alt_3_nnz_count_6, 0)
                __frontier_alt_3_size_12 = glam_size(_frontier_alt_3, 0)
                _frontier_use_dense_7 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                _frontier_to_sparse_13 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__frontier_0_alt_50, __frontier_0_in_dense_52, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_0, _frontier_alt_3, _frontier_to_sparse_13, _frontier_use_dense_7, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, ) = kernel_170462b7eeb84ace80ff54aea2e0d813(__frontier_alt_3_stored_11, __frontier_alt_3_size_12, __frontier_0_alt_50, __frontier_0_in_dense_52, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, _frontier_use_dense_7, _frontier_to_sparse_13)
                __frontier_alt_3_size_12 = glam_release!(__frontier_alt_3_size_12, glam_args)
                __frontier_alt_3_stored_11 = glam_release!(__frontier_alt_3_stored_11, glam_args)
                if _frontier_to_sparse_13[]
                    _frontier_to_sparse_13 = glam_release!(_frontier_to_sparse_13, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_0_alt_50, 0), ))
                    (__frontier_0_alt_50, __frontier_0_in_dense_52, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_0, _frontier_alt_3, _frontier_use_dense_7, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, ) = kernel_c549c130715246c39eb7a16ff6ec368d(__frontier_0_alt_50, __frontier_0_in_dense_52, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_0, _frontier_alt_3, _frontier_use_dense_7, _unvisited_alt_14, _unvisited_in_dense_16, G, level, level_idx, unvisited, frontier, finch_size(__frontier_0_alt_50, 0))
                else
                    _frontier_to_sparse_13 = glam_release!(_frontier_to_sparse_13, glam_args)
                end
            else
                frontier = glam_release!(frontier, glam_args)
                frontier = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_0_alt_50, 0), ))
                (__frontier_0_alt_50, __frontier_0_in_dense_52, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_0, _frontier_alt_3, _frontier_use_dense_7, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, ) = kernel_c549c130715246c39eb7a16ff6ec368d(__frontier_0_alt_50, __frontier_0_in_dense_52, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_0, _frontier_alt_3, _frontier_use_dense_7, _unvisited_alt_14, _unvisited_in_dense_16, G, level, level_idx, unvisited, frontier, finch_size(__frontier_0_alt_50, 0))
            end
        else
            __frontier_0_stored_9 = glam_dimension_size(_frontier_0, 0)
            _frontier_est_10 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _frontier_use_dense_7 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__frontier_0_alt_50, __frontier_0_in_dense_52, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_0, _frontier_alt_3, _frontier_use_dense_7, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, ) = kernel_509a0b3c1a344cec835bf7b9fac1ed09(__frontier_0_stored_9, __frontier_alt_3_size_8, __frontier_0_alt_50, __frontier_0_in_dense_52, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, _frontier_est_10, _frontier_use_dense_7)
            __frontier_0_stored_9 = glam_release!(__frontier_0_stored_9, glam_args)
            __frontier_alt_3_size_8 = glam_release!(__frontier_alt_3_size_8, glam_args)
            _frontier_est_10 = glam_release!(_frontier_est_10, glam_args)
            if _frontier_use_dense_7[]
                __frontier_alt_3_nnz_count_6 = glam_release!(__frontier_alt_3_nnz_count_6, glam_args)
                _frontier_alt_3 = glam_release!(_frontier_alt_3, glam_args)
                _frontier_alt_3 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_frontier_0, 0), ))
                __frontier_alt_3_nnz_count_6 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                ___frontier_alt_3_nnz_count_6_local_3138 = Finch.Scalar{0, Int64}(0)
                (__frontier_0_alt_50, __frontier_0_in_dense_52, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, __frontier_alt_3_nnz_count_6, ) = kernel_b2b9a719df9d42b1a70776513f57642a(_frontier_0, __frontier_0_alt_50, __frontier_0_in_dense_52, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, _frontier_alt_3, __frontier_alt_3_nnz_count_6, ___frontier_alt_3_nnz_count_6_local_3138, finch_size(_frontier_0, 0))
                ___frontier_alt_3_nnz_count_6_local_3138 = glam_release!(___frontier_alt_3_nnz_count_6_local_3138, glam_args)
                _frontier_use_dense_7 = glam_release!(_frontier_use_dense_7, glam_args)
                __frontier_alt_3_stored_11 = glam_nnz(_frontier_alt_3, __frontier_alt_3_nnz_count_6, 0)
                __frontier_alt_3_size_12 = glam_size(_frontier_alt_3, 0)
                _frontier_use_dense_7 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                _frontier_to_sparse_13 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__frontier_0_alt_50, __frontier_0_in_dense_52, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_0, _frontier_alt_3, _frontier_to_sparse_13, _frontier_use_dense_7, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, ) = kernel_170462b7eeb84ace80ff54aea2e0d813(__frontier_alt_3_stored_11, __frontier_alt_3_size_12, __frontier_0_alt_50, __frontier_0_in_dense_52, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, _frontier_use_dense_7, _frontier_to_sparse_13)
                __frontier_alt_3_size_12 = glam_release!(__frontier_alt_3_size_12, glam_args)
                __frontier_alt_3_stored_11 = glam_release!(__frontier_alt_3_stored_11, glam_args)
                if _frontier_to_sparse_13[]
                    _frontier_to_sparse_13 = glam_release!(_frontier_to_sparse_13, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_alt_3, 0), ))
                    (__frontier_0_alt_50, __frontier_0_in_dense_52, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_0, _frontier_alt_3, _frontier_use_dense_7, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, ) = kernel_d2a55a03727a4d3887bb0abfd46864d9(_frontier_alt_3, __frontier_0_alt_50, __frontier_0_in_dense_52, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_0, _frontier_use_dense_7, _unvisited_alt_14, _unvisited_in_dense_16, G, level, level_idx, unvisited, frontier, finch_size(_frontier_alt_3, 0))
                else
                    _frontier_to_sparse_13 = glam_release!(_frontier_to_sparse_13, glam_args)
                end
            else
                frontier = glam_release!(frontier, glam_args)
                frontier = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_0, 0), ))
                (__frontier_0_alt_50, __frontier_0_in_dense_52, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_0, _frontier_alt_3, _frontier_use_dense_7, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, ) = kernel_1a887dee99af4d8eab8175165ecad2a4(_frontier_0, __frontier_0_alt_50, __frontier_0_in_dense_52, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_alt_3, _frontier_use_dense_7, _unvisited_alt_14, _unvisited_in_dense_16, G, level, level_idx, unvisited, frontier, finch_size(_frontier_0, 0))
            end
        end
        _frontier_in_dense_5 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (__frontier_0_alt_50, __frontier_0_in_dense_52, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_0, _frontier_alt_3, _frontier_in_dense_5, _frontier_use_dense_7, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, ) = kernel_271d447070004d5cacb9cab97fa16a8b(_frontier_use_dense_7, level_idx, __frontier_0_alt_50, __frontier_0_in_dense_52, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, unvisited, _frontier_in_dense_5)
        if _frontier_use_dense_7[]
            _frontier_use_dense_7 = glam_release!(_frontier_use_dense_7, glam_args)
            nonempty = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            _nonempty_local_3348 = Finch.Scalar{false, Bool}(false)
            (__frontier_0_alt_50, __frontier_0_in_dense_52, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_0, _frontier_alt_3, _frontier_in_dense_5, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_49897c50b34e4adfa441162841d01ebb(_frontier_alt_3, __frontier_0_alt_50, __frontier_0_in_dense_52, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_0, _frontier_in_dense_5, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, nonempty, _nonempty_local_3348, finch_size(_frontier_alt_3, 0))
            _nonempty_local_3348 = glam_release!(_nonempty_local_3348, glam_args)
        else
            _frontier_use_dense_7 = glam_release!(_frontier_use_dense_7, glam_args)
            nonempty = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            _nonempty_local_3403 = Finch.Scalar{false, Bool}(false)
            (__frontier_0_alt_50, __frontier_0_in_dense_52, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_0, _frontier_alt_3, _frontier_in_dense_5, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_f187301a237a484c97da037254ec5f7b(frontier, __frontier_0_alt_50, __frontier_0_in_dense_52, _G_stored_57, _G_stored_58, _G_stored_67, _G_stored_68, _G_stored_77, _G_stored_78, _G_stored_87, _G_stored_88, _frontier_0, _frontier_alt_3, _frontier_in_dense_5, _unvisited_alt_14, _unvisited_in_dense_16, G, level, level_idx, unvisited, nonempty, _nonempty_local_3403, finch_size(frontier, 0))
            _nonempty_local_3403 = glam_release!(_nonempty_local_3403, glam_args)
        end
    end
    nonempty = glam_release!(nonempty, glam_args)
    ___frontier_0_alt_50_nnz_count_53 = glam_release!(___frontier_0_alt_50_nnz_count_53, glam_args)
    __frontier_0_alt_50 = glam_release!(__frontier_0_alt_50, glam_args)
    __frontier_alt_3_nnz_count_6 = glam_release!(__frontier_alt_3_nnz_count_6, glam_args)
    _G_stored_57 = glam_release!(_G_stored_57, glam_args)
    _G_stored_58 = glam_release!(_G_stored_58, glam_args)
    _G_stored_67 = glam_release!(_G_stored_67, glam_args)
    _G_stored_68 = glam_release!(_G_stored_68, glam_args)
    _G_stored_77 = glam_release!(_G_stored_77, glam_args)
    _G_stored_78 = glam_release!(_G_stored_78, glam_args)
    _G_stored_87 = glam_release!(_G_stored_87, glam_args)
    _G_stored_88 = glam_release!(_G_stored_88, glam_args)
    _frontier_0 = glam_release!(_frontier_0, glam_args)
    _frontier_alt_3 = glam_release!(_frontier_alt_3, glam_args)
    _unvisited_alt_14 = glam_release!(_unvisited_alt_14, glam_args)
    _unvisited_nnz_count_17 = glam_release!(_unvisited_nnz_count_17, glam_args)
    frontier = glam_release!(frontier, glam_args)
    level_idx = glam_release!(level_idx, glam_args)
    unvisited = glam_release!(unvisited, glam_args)
    if _frontier_in_dense_5[]
        _frontier_in_dense_5 = glam_release!(_frontier_in_dense_5, glam_args)
    else
        _frontier_in_dense_5 = glam_release!(_frontier_in_dense_5, glam_args)
    end
    _unvisited_in_alt_49 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    (__frontier_0_in_dense_52, _unvisited_in_alt_49, level, ) = kernel_f9cc3d06bbba44dbb1caca8584923970(_unvisited_in_dense_16, __frontier_0_in_dense_52, level, _unvisited_in_alt_49)
    _unvisited_in_dense_16 = glam_release!(_unvisited_in_dense_16, glam_args)
    if _unvisited_in_alt_49[]
        _unvisited_in_alt_49 = glam_release!(_unvisited_in_alt_49, glam_args)
    else
        _unvisited_in_alt_49 = glam_release!(_unvisited_in_alt_49, glam_args)
    end
    if __frontier_0_in_dense_52[]
        __frontier_0_in_dense_52 = glam_release!(__frontier_0_in_dense_52, glam_args)
    else
        __frontier_0_in_dense_52 = glam_release!(__frontier_0_in_dense_52, glam_args)
    end
    return (level, )
end

function glam_call(sources, perms, targets, args...)
    empty!(GLAM_TRANSPOSES)
    empty!(GLAM_PROVIDED)
    glam_register_transposes!(sources, perms, targets)
    results = bfs(args...)
    empty!(GLAM_TRANSPOSES)
    empty!(GLAM_PROVIDED)
    return results
end

end
