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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_nnz_count#12468 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_nnz_count#12468_local#12585 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: G, frontier, level, level_idx, nonempty, unvisited, #unvisited_nnz_count#12468
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = 1
        v10 = 1
        v11 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_53496ec7ce9b4b4080ffcd138f92fbb7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v4 .= false
        for v19 = 1:v9
            for v20 = 1:v10
                let v21 = v0[v20,v19]
                    if !isequal(v21,false)
                        v4[v20,v19] <<Finch.initwrite(false)>>= v21
                    end
                end
            end
        end
        v8 .= 0
        for v22 = 1:v11
            for v23 = 1:v12
                v1[v23,v22] := true
                v8[] += !isequal(true,false)
            end
        end
        v5[] := 1
        v6[] := true
        v7 .= 0
        v7[] := v8[]
        return v2,v4,v3,v5,v6,v1,v7
    end
end)

# block kernel 1
# arguments: ##G_T#12460_stored#12467 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#12460 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#12464 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12465 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#12456 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#12474 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#12477 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#12460_stored#12467, ##G_T#12460_stored#12470, #G_T#12460, #G_stored#12464, #G_stored#12465, #frontier#12456, #frontier_alt#12474, #frontier_in_dense#12477, G, frontier, level, level_idx, nonempty, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
    Finch.@finch_kernel function kernel_c338ff71ac9148f1ba214f5c0085eb29(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13[] := false
        return v0,v1,v2,v3,v4,v5,v6,v13,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 2
# arguments: ##G_T#12460_stored#12467 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#12456_alt#12490 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#12460 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#12464 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12465 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#12456 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#12474 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#12477 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#12456_in_dense#12493 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#12460_stored#12467, ##G_T#12460_stored#12470, ##frontier#12456_alt#12490, ##frontier#12456_in_dense#12493, #G_T#12460, #G_stored#12464, #G_stored#12465, #frontier#12456, #frontier_alt#12474, #frontier_in_dense#12477, G, frontier, level, level_idx, nonempty, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v13 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
    Finch.@finch_kernel function kernel_1ea5a29517b7458d94894e13d2a4a011(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v15[] := false
        return v0,v1,v2,v15,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 3
# arguments: level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), #frontier_alt#12474 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#12460_stored#12467 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12515 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12518 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12545 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12548 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#12456_alt#12490 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#12460 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#12464 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12465 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12501 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12502 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12531 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#12456 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_nnz_count#12468 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_nnz_delta#12678 :: FiberTensorFType(ElementLevelFType(fv=0)), #level_idx_local#12747 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_nnz_delta#12678_local#12750 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#12460_stored#12467, ##G_T#12460_stored#12470, ##G_T#12460_stored#12515, ##G_T#12460_stored#12518, ##G_T#12460_stored#12545, ##G_T#12460_stored#12548, ##frontier#12456_alt#12490, #G_T#12460, #G_stored#12464, #G_stored#12465, #G_stored#12501, #G_stored#12502, #G_stored#12531, #G_stored#12532, #frontier#12456, #frontier_alt#12474, G, frontier, level, level_idx, unvisited, #unvisited_nnz_count#12468
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v22 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v23 = Finch.Scalar{0, Int64}(0)
        v24 = Finch.Scalar{0, Int64}(0)
        v25 = 1
        v26 = 1
    Finch.@finch_kernel function kernel_ab62f4a7586047fa9686f1a96328bee2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26)
        v23 .= 0
        v23[] := v2[]
        v24 .= 0
        for v41 = 1:v25
            for v42 = 1:v26
                let v43 = v1[v42,v41]
                    v0[v42,v41] |= (v43 * v23[])
                    v24[] += Finch.logical_and(v3[v42,v41],v43)
                end
            end
        end
        v21[] += -(v24[])
        for v44 = 1:v25
            for v45 = 1:v26
                v3[v45,v44] <<Finch.logical_and>>= iszero(v1[v45,v44])
            end
        end
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v1,v19,v20,v0,v2,v3,v21
    end
end)

# block kernel 4
# arguments: #frontier_stored#12461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#12462 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#12463 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12464 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12465 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#12466 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#12460_stored#12467 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#12469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12515 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12518 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12545 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12548 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#12456_alt#12490 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#12460 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#12501 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12502 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12531 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#12456 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#12474 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #push_pull_cost#12471 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#12472 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#12473 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#12460_stored#12467, ##G_T#12460_stored#12470, ##G_T#12460_stored#12515, ##G_T#12460_stored#12518, ##G_T#12460_stored#12545, ##G_T#12460_stored#12548, ##frontier#12456_alt#12490, #G_T#12460, #G_stored#12464, #G_stored#12465, #G_stored#12501, #G_stored#12502, #G_stored#12531, #G_stored#12532, #frontier#12456, #frontier_alt#12474, #push_pull_condition#12473, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])), 1), 1))
        v24 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v26 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v27 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v28 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
    Finch.@finch_kernel function kernel_18f7b2b931aa4f3b8526afb9c0c05e0e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28)
        v26[] := ((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1))
        v27[] := ((max(min(v0[],v1[]),1) * max(min(v6[],v7[]),1)) * max(min(v2[],v8[]),1))
        v28[] := (v26[] <= v27[])
        return v6,v8,v9,v10,v11,v12,v13,v14,v3,v4,v15,v16,v17,v18,v19,v20,v28,v21,v22,v23,v24,v25
    end
end)

# block kernel 5
# arguments: ##frontier_alt#12474_stored#12498 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#12499 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#12474_stored#12500 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12501 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12502 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#12503 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#12456_alt#12490_size#12496 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#12456_alt#12490_size#12497 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#12460_stored#12467 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12515 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12518 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12545 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12548 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#12456_alt#12490 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#12460 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#12464 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12465 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12531 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#12456 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#12474 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#12456_est#12504 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#12456_use_dense#12495 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#12460_stored#12467, ##G_T#12460_stored#12470, ##G_T#12460_stored#12515, ##G_T#12460_stored#12518, ##G_T#12460_stored#12545, ##G_T#12460_stored#12548, ##frontier#12456_alt#12490, ##frontier#12456_use_dense#12495, #G_T#12460, #G_stored#12464, #G_stored#12465, #G_stored#12501, #G_stored#12502, #G_stored#12531, #G_stored#12532, #frontier#12456, #frontier_alt#12474, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])), 1), 1))
        v25 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v27 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v28 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
    Finch.@finch_kernel function kernel_096f2a45ad3442dfad139d7a205f9aa4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28)
        v27[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1)),(v6[] * v7[]))
        v28[] := (v27[] > (0.04 * (v6[] * v7[])))
        return v8,v9,v10,v11,v12,v13,v14,v28,v15,v16,v17,v3,v4,v18,v19,v20,v21,v22,v23,v24,v25,v26
    end
end)

# block kernel 6
# arguments: #frontier_alt#12474 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#12460_stored#12467 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12515 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12518 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12545 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12548 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#12460 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#12464 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12465 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12501 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12502 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12531 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#12456 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#12456_alt#12490 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ###frontier#12456_alt#12490_nnz_count#12494 :: FiberTensorFType(ElementLevelFType(fv=0)), ####frontier#12456_alt#12490_nnz_count#12494_local#13041 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#12460_stored#12467, ##G_T#12460_stored#12470, ##G_T#12460_stored#12515, ##G_T#12460_stored#12518, ##G_T#12460_stored#12545, ##G_T#12460_stored#12548, ##frontier#12456_alt#12490, #G_T#12460, #G_stored#12464, #G_stored#12465, #G_stored#12501, #G_stored#12502, #G_stored#12531, #G_stored#12532, #frontier#12456, #frontier_alt#12474, G, frontier, level, level_idx, unvisited, ###frontier#12456_alt#12490_nnz_count#12494
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])), 1), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v22 = Finch.Scalar{0, Int64}(0)
        v23 = 1
        v24 = 1
        v26 = 1
    Finch.@finch_kernel function kernel_8b273bb43d124302af9f8cfe2e733b42(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v26)
        v20 .= false
        for v39 = 1:v23
            for v40 = 1:v24
                let v41 = v0[v40,v39]
                    if !isequal(v41,false)
                        for v42 = 1:v26
                            v20[v42,v39] <<Finch.logical_or>>= Finch.logical_and(Finch.logical_and(v41,v1[v42,v40]),v2[v42,v39])
                        end
                    end
                end
            end
        end
        v22 .= 0
        for v43 = 1:v23
            for v44 = 1:v26
                v22[] += !isequal(v20[v44,v43],false)
            end
        end
        v21 .= 0
        v21[] := v22[]
        return v3,v4,v5,v6,v7,v8,v20,v9,v10,v11,v12,v13,v14,v15,v16,v0,v1,v17,v18,v19,v2,v21
    end
end)

# block kernel 7
# arguments: ###frontier#12456_alt#12490_stored#12505 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#12456_alt#12490_stored#12506 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#12456_alt#12490_size#12507 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#12456_alt#12490_size#12508 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#12460_stored#12467 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12515 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12518 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12545 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12548 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#12456_alt#12490 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#12460 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#12464 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12465 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12501 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12502 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12531 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#12456 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#12474 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#12456_use_dense#12495 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#12456_to_sparse#12509 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#12460_stored#12467, ##G_T#12460_stored#12470, ##G_T#12460_stored#12515, ##G_T#12460_stored#12518, ##G_T#12460_stored#12545, ##G_T#12460_stored#12548, ##frontier#12456_alt#12490, ##frontier#12456_to_sparse#12509, ##frontier#12456_use_dense#12495, #G_T#12460, #G_stored#12464, #G_stored#12465, #G_stored#12501, #G_stored#12502, #G_stored#12531, #G_stored#12532, #frontier#12456, #frontier_alt#12474, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])), 1), 1))
        v23 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v25 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v26 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
    Finch.@finch_kernel function kernel_28f3591f50dd435ca92a0f364559a38c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26)
        v25[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v26 .= false
        v26[] <<Finch.initwrite(false)>>= iszero(v25[])
        return v4,v5,v6,v7,v8,v9,v10,v26,v25,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24
    end
end)

# block kernel 8
# arguments: ##frontier#12456_alt#12490 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#12460_stored#12467 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12515 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12518 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12545 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12548 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#12456_use_dense#12495 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#12460 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#12464 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12465 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12501 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12502 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12531 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#12474 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#12456 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#12460_stored#12467, ##G_T#12460_stored#12470, ##G_T#12460_stored#12515, ##G_T#12460_stored#12518, ##G_T#12460_stored#12545, ##G_T#12460_stored#12548, ##frontier#12456_alt#12490, ##frontier#12456_use_dense#12495, #G_T#12460, #G_stored#12464, #G_stored#12465, #G_stored#12501, #G_stored#12502, #G_stored#12531, #G_stored#12532, #frontier#12456, #frontier_alt#12474, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])), 1), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v22 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_86a7eab6587e4c5899cce1d62f9f7add(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v21 .= false
        for v38 = 1:v22
            for v39 = 1:v23
                let v40 = v0[v39,v38]
                    if !isequal(v40,false)
                        v21[v39,v38] <<Finch.initwrite(false)>>= v40
                    end
                end
            end
        end
        return v1,v2,v3,v4,v5,v6,v0,v7,v8,v9,v10,v11,v12,v13,v14,v21,v15,v16,v17,v18,v19,v20
    end
end)

# block kernel 9
# arguments: #frontier_alt#12474 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#12460_stored#12467 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12515 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12518 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12545 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12548 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#12456_alt#12490 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#12456_use_dense#12495 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#12460 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#12464 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12465 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12501 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12502 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12531 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#12456 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#12460_stored#12467, ##G_T#12460_stored#12470, ##G_T#12460_stored#12515, ##G_T#12460_stored#12518, ##G_T#12460_stored#12545, ##G_T#12460_stored#12548, ##frontier#12456_alt#12490, ##frontier#12456_use_dense#12495, #G_T#12460, #G_stored#12464, #G_stored#12465, #G_stored#12501, #G_stored#12502, #G_stored#12531, #G_stored#12532, #frontier#12456, #frontier_alt#12474, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])), 1), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v22 = 1
        v23 = 1
        v25 = 1
    Finch.@finch_kernel function kernel_7137e8aca2b841a78c8f8e661cf6cf79(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v25)
        v21 .= false
        for v38 = 1:v22
            for v39 = 1:v23
                let v40 = v0[v39,v38]
                    if !isequal(v40,false)
                        for v41 = 1:v25
                            let v42 = v2[v41,v38]
                                let v43 = v1[v41,v39]
                                    if !isequal(Finch.logical_and(Finch.logical_and(v40,v43),v42),false)
                                        v21[v41,v38] <<Finch.logical_or>>= Finch.logical_and(Finch.logical_and(v40,v43),v42)
                                    end
                                end
                            end
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v21,v0,v1,v18,v19,v20,v2
    end
end)

# block kernel 10
# arguments: ##frontier#12456_use_dense#12495 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#12460_stored#12467 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12515 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12518 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12545 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12548 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#12456_alt#12490 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#12460 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#12464 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12465 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12501 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12502 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12531 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#12456 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#12474 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#12456_in_dense#12493 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#12460_stored#12467, ##G_T#12460_stored#12470, ##G_T#12460_stored#12515, ##G_T#12460_stored#12518, ##G_T#12460_stored#12545, ##G_T#12460_stored#12548, ##frontier#12456_alt#12490, ##frontier#12456_in_dense#12493, #G_T#12460, #G_stored#12464, #G_stored#12465, #G_stored#12501, #G_stored#12502, #G_stored#12531, #G_stored#12532, #frontier#12456, #frontier_alt#12474, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])), 1), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v22 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
    Finch.@finch_kernel function kernel_28a2178123b247bbbad55cc5b6878585(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v22 .= false
        v22[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v22,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21
    end
end)

# block kernel 11
# arguments: ##frontier_alt#12474_stored#12513 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#12514 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12515 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#12516 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#12474_size#12517 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#12460_stored#12518 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#12456_alt#12490_size#12511 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#12456_alt#12490_size#12512 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#12460_stored#12467 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12545 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12548 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#12456_alt#12490 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#12460 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#12464 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12465 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12501 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12502 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12531 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#12456 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#12474 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#12456_est#12519 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#12456_use_dense#12510 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#12460_stored#12467, ##G_T#12460_stored#12470, ##G_T#12460_stored#12515, ##G_T#12460_stored#12518, ##G_T#12460_stored#12545, ##G_T#12460_stored#12548, ##frontier#12456_alt#12490, ##frontier#12456_use_dense#12510, #G_T#12460, #G_stored#12464, #G_stored#12465, #G_stored#12501, #G_stored#12502, #G_stored#12531, #G_stored#12532, #frontier#12456, #frontier_alt#12474, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])), 1), 1))
        v25 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v27 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v28 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
    Finch.@finch_kernel function kernel_c102658a2eed4a4b853b36cb2c318665(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28)
        v27[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1)),(v6[] * v7[]))
        v28[] := (v27[] > (0.04 * (v6[] * v7[])))
        return v8,v9,v2,v5,v10,v11,v12,v28,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26
    end
end)

# block kernel 12
# arguments: #frontier_alt#12474 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#12460 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#12460_stored#12467 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12515 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12518 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12545 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12548 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12464 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12465 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12501 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12502 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12531 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#12456 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#12456_alt#12490 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ###frontier#12456_alt#12490_nnz_count#12494 :: FiberTensorFType(ElementLevelFType(fv=0)), #short_circuit#13375 :: ShortCircuitScalarFType(_fill_type=StaticFillFType(np.False_), _element_type=finch.bool), ####frontier#12456_alt#12490_nnz_count#12494_local#13441 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#12460_stored#12467, ##G_T#12460_stored#12470, ##G_T#12460_stored#12515, ##G_T#12460_stored#12518, ##G_T#12460_stored#12545, ##G_T#12460_stored#12548, ##frontier#12456_alt#12490, #G_T#12460, #G_stored#12464, #G_stored#12465, #G_stored#12501, #G_stored#12502, #G_stored#12531, #G_stored#12532, #frontier#12456, #frontier_alt#12474, G, frontier, level, level_idx, unvisited, ###frontier#12456_alt#12490_nnz_count#12494
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])), 1), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v22 = Finch.ShortCircuitScalar{false, Bool}()
        v23 = Finch.Scalar{0, Int64}(0)
        v24 = 1
        v25 = 1
        v26 = 1
    Finch.@finch_kernel function kernel_0244e66cb516484883b5a3283ec112db(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26)
        v20 .= false
        v23 .= 0
        for v40 = 1:v24
            for v41 = 1:v26
                let v42 = v2[v41,v40]
                    if !isequal(v42,false)
                        v22 .= false
                        for v43 = 1:v25
                            v22[] <<Finch.logical_or>>= Finch.logical_and(Finch.logical_and(v0[v43,v40],v1[v43,v41]),v42)
                        end
                        v20[v41,v40] <<Finch.logical_or>>= v22[]
                        v23[] += !isequal(v22[],false)
                    end
                end
            end
        end
        v21 .= 0
        v21[] := v23[]
        return v3,v4,v5,v6,v7,v8,v20,v1,v9,v10,v11,v12,v13,v14,v15,v0,v16,v17,v18,v19,v2,v21
    end
end)

# block kernel 13
# arguments: ###frontier#12456_alt#12490_stored#12520 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#12456_alt#12490_stored#12521 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#12456_alt#12490_size#12522 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#12456_alt#12490_size#12523 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#12460_stored#12467 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12515 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12518 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12545 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12548 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#12456_alt#12490 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#12460 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#12464 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12465 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12501 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12502 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12531 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#12456 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#12474 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#12456_use_dense#12510 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#12456_to_sparse#12524 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#12460_stored#12467, ##G_T#12460_stored#12470, ##G_T#12460_stored#12515, ##G_T#12460_stored#12518, ##G_T#12460_stored#12545, ##G_T#12460_stored#12548, ##frontier#12456_alt#12490, ##frontier#12456_to_sparse#12524, ##frontier#12456_use_dense#12510, #G_T#12460, #G_stored#12464, #G_stored#12465, #G_stored#12501, #G_stored#12502, #G_stored#12531, #G_stored#12532, #frontier#12456, #frontier_alt#12474, G, frontier, level, level_idx, unvisited
# reuses kernel_28f3591f50dd435ca92a0f364559a38c

# block kernel 14
# arguments: ##frontier#12456_alt#12490 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#12460_stored#12467 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12515 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12518 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12545 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12548 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#12456_use_dense#12510 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#12460 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#12464 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12465 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12501 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12502 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12531 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#12474 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#12456 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#12460_stored#12467, ##G_T#12460_stored#12470, ##G_T#12460_stored#12515, ##G_T#12460_stored#12518, ##G_T#12460_stored#12545, ##G_T#12460_stored#12548, ##frontier#12456_alt#12490, ##frontier#12456_use_dense#12510, #G_T#12460, #G_stored#12464, #G_stored#12465, #G_stored#12501, #G_stored#12502, #G_stored#12531, #G_stored#12532, #frontier#12456, #frontier_alt#12474, G, frontier, level, level_idx, unvisited
# reuses kernel_86a7eab6587e4c5899cce1d62f9f7add

# block kernel 15
# arguments: #frontier_alt#12474 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#12460 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#12460_stored#12467 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12515 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12518 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12545 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12548 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#12456_alt#12490 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#12456_use_dense#12510 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#12464 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12465 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12501 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12502 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12531 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#12456 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #short_circuit#13444 :: ShortCircuitScalarFType(_fill_type=StaticFillFType(np.False_), _element_type=finch.bool)
# produces: ##G_T#12460_stored#12467, ##G_T#12460_stored#12470, ##G_T#12460_stored#12515, ##G_T#12460_stored#12518, ##G_T#12460_stored#12545, ##G_T#12460_stored#12548, ##frontier#12456_alt#12490, ##frontier#12456_use_dense#12510, #G_T#12460, #G_stored#12464, #G_stored#12465, #G_stored#12501, #G_stored#12502, #G_stored#12531, #G_stored#12532, #frontier#12456, #frontier_alt#12474, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])), 1), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v22 = Finch.ShortCircuitScalar{false, Bool}()
        v23 = 1
        v24 = 1
        v25 = 1
    Finch.@finch_kernel function kernel_f848ee8d83e9441fab2a3ae9011e51f6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25)
        v21 .= false
        for v39 = 1:v23
            for v40 = 1:v25
                let v41 = v2[v40,v39]
                    if !isequal(v41,false)
                        v22 .= false
                        for v42 = 1:v24
                            v22[] <<Finch.logical_or>>= Finch.logical_and(Finch.logical_and(v0[v42,v39],v1[v42,v40]),v41)
                        end
                        if !isequal(v22[],false)
                            v21[v40,v39] <<Finch.logical_or>>= v22[]
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v1,v11,v12,v13,v14,v15,v16,v21,v0,v17,v18,v19,v20,v2
    end
end)

# block kernel 16
# arguments: ##frontier#12456_use_dense#12510 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#12460_stored#12467 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12515 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12518 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12545 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12548 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#12456_alt#12490 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#12460 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#12464 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12465 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12501 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12502 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12531 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#12456 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#12474 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#12456_in_dense#12493 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#12460_stored#12467, ##G_T#12460_stored#12470, ##G_T#12460_stored#12515, ##G_T#12460_stored#12518, ##G_T#12460_stored#12545, ##G_T#12460_stored#12548, ##frontier#12456_alt#12490, ##frontier#12456_in_dense#12493, #G_T#12460, #G_stored#12464, #G_stored#12465, #G_stored#12501, #G_stored#12502, #G_stored#12531, #G_stored#12532, #frontier#12456, #frontier_alt#12474, G, frontier, level, level_idx, unvisited
# reuses kernel_28a2178123b247bbbad55cc5b6878585

# block kernel 17
# arguments: level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#12460_stored#12467 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12515 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12518 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12545 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12548 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#12456_alt#12490 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#12460 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#12464 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12465 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12501 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12502 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12531 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#12456 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#12474 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_nnz_count#12468 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_nnz_delta#12753 :: FiberTensorFType(ElementLevelFType(fv=0)), #level_idx_local#12822 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_nnz_delta#12753_local#12825 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#12460_stored#12467, ##G_T#12460_stored#12470, ##G_T#12460_stored#12515, ##G_T#12460_stored#12518, ##G_T#12460_stored#12545, ##G_T#12460_stored#12548, ##frontier#12456_alt#12490, #G_T#12460, #G_stored#12464, #G_stored#12465, #G_stored#12501, #G_stored#12502, #G_stored#12531, #G_stored#12532, #frontier#12456, #frontier_alt#12474, G, frontier, level, level_idx, unvisited, #unvisited_nnz_count#12468
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v22 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v23 = Finch.Scalar{0, Int64}(0)
        v24 = Finch.Scalar{0, Int64}(0)
        v25 = 1
        v26 = 1
    Finch.@finch_kernel function kernel_2facf4e37cb34d0ba3f6a27aa92dce88(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26)
        v23 .= 0
        v23[] := v2[]
        v24 .= 0
        for v41 = 1:v25
            for v42 = 1:v26
                let v43 = v1[v42,v41]
                    v0[v42,v41] |= (v43 * v23[])
                    v24[] += Finch.logical_and(v3[v42,v41],v43)
                end
            end
        end
        v21[] += -(v24[])
        for v44 = 1:v25
            for v45 = 1:v26
                v3[v45,v44] <<Finch.logical_and>>= iszero(v1[v45,v44])
            end
        end
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v1,v0,v2,v3,v21
    end
end)

# block kernel 18
# arguments: #frontier_stored#12461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#12462 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#12463 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12464 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12465 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#12466 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#12460_stored#12467 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#12469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12515 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12518 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12545 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12548 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#12456_alt#12490 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#12460 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#12501 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12502 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12531 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#12456 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#12474 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #push_pull_cost#12471 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#12472 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#12473 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#12460_stored#12467, ##G_T#12460_stored#12470, ##G_T#12460_stored#12515, ##G_T#12460_stored#12518, ##G_T#12460_stored#12545, ##G_T#12460_stored#12548, ##frontier#12456_alt#12490, #G_T#12460, #G_stored#12464, #G_stored#12465, #G_stored#12501, #G_stored#12502, #G_stored#12531, #G_stored#12532, #frontier#12456, #frontier_alt#12474, #push_pull_condition#12473, G, frontier, level, level_idx, unvisited
# reuses kernel_18f7b2b931aa4f3b8526afb9c0c05e0e

# block kernel 19
# arguments: #frontier_stored#12528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#12529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#12530 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12531 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#12533 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#12456_alt#12490_size#12526 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#12456_alt#12490_size#12527 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#12460_stored#12467 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12515 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12518 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12545 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12548 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#12456_alt#12490 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#12460 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#12464 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12465 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12501 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12502 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#12456 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#12474 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#12456_est#12534 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#12456_use_dense#12525 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#12460_stored#12467, ##G_T#12460_stored#12470, ##G_T#12460_stored#12515, ##G_T#12460_stored#12518, ##G_T#12460_stored#12545, ##G_T#12460_stored#12548, ##frontier#12456_alt#12490, ##frontier#12456_use_dense#12525, #G_T#12460, #G_stored#12464, #G_stored#12465, #G_stored#12501, #G_stored#12502, #G_stored#12531, #G_stored#12532, #frontier#12456, #frontier_alt#12474, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])), 1), 1))
        v25 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v27 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v28 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
    Finch.@finch_kernel function kernel_646a029032f64e978e58fdfe04e2422d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28)
        v27[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1)),(v6[] * v7[]))
        v28[] := (v27[] > (0.04 * (v6[] * v7[])))
        return v8,v9,v10,v11,v12,v13,v14,v28,v15,v16,v17,v18,v19,v3,v4,v20,v21,v22,v23,v24,v25,v26
    end
end)

# block kernel 20
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#12460_stored#12467 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12515 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12518 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12545 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12548 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#12460 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#12464 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12465 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12501 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12502 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12531 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#12456 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#12474 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#12456_alt#12490 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ###frontier#12456_alt#12490_nnz_count#12494 :: FiberTensorFType(ElementLevelFType(fv=0)), ####frontier#12456_alt#12490_nnz_count#12494_local#13917 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#12460_stored#12467, ##G_T#12460_stored#12470, ##G_T#12460_stored#12515, ##G_T#12460_stored#12518, ##G_T#12460_stored#12545, ##G_T#12460_stored#12548, ##frontier#12456_alt#12490, #G_T#12460, #G_stored#12464, #G_stored#12465, #G_stored#12501, #G_stored#12502, #G_stored#12531, #G_stored#12532, #frontier#12456, #frontier_alt#12474, G, frontier, level, level_idx, unvisited, ###frontier#12456_alt#12490_nnz_count#12494
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])), 1), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v22 = Finch.Scalar{0, Int64}(0)
        v23 = 1
        v24 = 1
        v26 = 1
    Finch.@finch_kernel function kernel_cbf763abf7bf444b90925cf01d89295d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v26)
        v20 .= false
        for v39 = 1:v23
            for v40 = 1:v24
                let v41 = v0[v40,v39]
                    if !isequal(v41,false)
                        for v42 = 1:v26
                            v20[v42,v39] <<Finch.logical_or>>= Finch.logical_and(Finch.logical_and(v41,v1[v42,v40]),v2[v42,v39])
                        end
                    end
                end
            end
        end
        v22 .= 0
        for v43 = 1:v23
            for v44 = 1:v26
                v22[] += !isequal(v20[v44,v43],false)
            end
        end
        v21 .= 0
        v21[] := v22[]
        return v3,v4,v5,v6,v7,v8,v20,v9,v10,v11,v12,v13,v14,v15,v16,v17,v1,v0,v18,v19,v2,v21
    end
end)

# block kernel 21
# arguments: ###frontier#12456_alt#12490_stored#12535 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#12456_alt#12490_stored#12536 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#12456_alt#12490_size#12537 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#12456_alt#12490_size#12538 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#12460_stored#12467 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12515 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12518 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12545 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12548 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#12456_alt#12490 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#12460 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#12464 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12465 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12501 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12502 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12531 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#12456 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#12474 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#12456_use_dense#12525 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#12456_to_sparse#12539 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#12460_stored#12467, ##G_T#12460_stored#12470, ##G_T#12460_stored#12515, ##G_T#12460_stored#12518, ##G_T#12460_stored#12545, ##G_T#12460_stored#12548, ##frontier#12456_alt#12490, ##frontier#12456_to_sparse#12539, ##frontier#12456_use_dense#12525, #G_T#12460, #G_stored#12464, #G_stored#12465, #G_stored#12501, #G_stored#12502, #G_stored#12531, #G_stored#12532, #frontier#12456, #frontier_alt#12474, G, frontier, level, level_idx, unvisited
# reuses kernel_28f3591f50dd435ca92a0f364559a38c

# block kernel 22
# arguments: ##frontier#12456_alt#12490 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#12460_stored#12467 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12515 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12518 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12545 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12548 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#12456_use_dense#12525 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#12460 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#12464 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12465 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12501 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12502 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12531 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#12474 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#12456 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#12460_stored#12467, ##G_T#12460_stored#12470, ##G_T#12460_stored#12515, ##G_T#12460_stored#12518, ##G_T#12460_stored#12545, ##G_T#12460_stored#12548, ##frontier#12456_alt#12490, ##frontier#12456_use_dense#12525, #G_T#12460, #G_stored#12464, #G_stored#12465, #G_stored#12501, #G_stored#12502, #G_stored#12531, #G_stored#12532, #frontier#12456, #frontier_alt#12474, G, frontier, level, level_idx, unvisited
# reuses kernel_86a7eab6587e4c5899cce1d62f9f7add

# block kernel 23
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#12460_stored#12467 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12515 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12518 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12545 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12548 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#12456_alt#12490 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#12456_use_dense#12525 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#12460 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#12464 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12465 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12501 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12502 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12531 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#12474 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#12456 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#12460_stored#12467, ##G_T#12460_stored#12470, ##G_T#12460_stored#12515, ##G_T#12460_stored#12518, ##G_T#12460_stored#12545, ##G_T#12460_stored#12548, ##frontier#12456_alt#12490, ##frontier#12456_use_dense#12525, #G_T#12460, #G_stored#12464, #G_stored#12465, #G_stored#12501, #G_stored#12502, #G_stored#12531, #G_stored#12532, #frontier#12456, #frontier_alt#12474, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])), 1), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v22 = 1
        v23 = 1
        v25 = 1
    Finch.@finch_kernel function kernel_a75ccc028d6543249c2c329d130c8a81(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v25)
        v21 .= false
        for v38 = 1:v22
            for v39 = 1:v23
                let v40 = v0[v39,v38]
                    if !isequal(v40,false)
                        for v41 = 1:v25
                            let v42 = v2[v41,v38]
                                let v43 = v1[v41,v39]
                                    if !isequal(Finch.logical_and(Finch.logical_and(v40,v43),v42),false)
                                        v21[v41,v38] <<Finch.logical_or>>= Finch.logical_and(Finch.logical_and(v40,v43),v42)
                                    end
                                end
                            end
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v21,v18,v1,v0,v19,v20,v2
    end
end)

# block kernel 24
# arguments: ##frontier#12456_use_dense#12525 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#12460_stored#12467 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12515 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12518 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12545 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12548 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#12456_alt#12490 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#12460 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#12464 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12465 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12501 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12502 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12531 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#12456 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#12474 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#12456_in_dense#12493 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#12460_stored#12467, ##G_T#12460_stored#12470, ##G_T#12460_stored#12515, ##G_T#12460_stored#12518, ##G_T#12460_stored#12545, ##G_T#12460_stored#12548, ##frontier#12456_alt#12490, ##frontier#12456_in_dense#12493, #G_T#12460, #G_stored#12464, #G_stored#12465, #G_stored#12501, #G_stored#12502, #G_stored#12531, #G_stored#12532, #frontier#12456, #frontier_alt#12474, G, frontier, level, level_idx, unvisited
# reuses kernel_28a2178123b247bbbad55cc5b6878585

# block kernel 25
# arguments: #frontier_stored#12543 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#12544 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12545 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#12546 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#12547 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12548 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#12456_alt#12490_size#12541 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#12456_alt#12490_size#12542 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#12460_stored#12467 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12515 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12518 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#12456_alt#12490 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#12460 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#12464 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12465 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12501 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12502 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12531 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#12456 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#12474 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#12456_est#12549 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#12456_use_dense#12540 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#12460_stored#12467, ##G_T#12460_stored#12470, ##G_T#12460_stored#12515, ##G_T#12460_stored#12518, ##G_T#12460_stored#12545, ##G_T#12460_stored#12548, ##frontier#12456_alt#12490, ##frontier#12456_use_dense#12540, #G_T#12460, #G_stored#12464, #G_stored#12465, #G_stored#12501, #G_stored#12502, #G_stored#12531, #G_stored#12532, #frontier#12456, #frontier_alt#12474, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])), 1), 1))
        v25 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v27 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v28 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
    Finch.@finch_kernel function kernel_5af41eb20d6c4e719a75bd84f2d9e4b1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28)
        v27[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1)),(v6[] * v7[]))
        v28[] := (v27[] > (0.04 * (v6[] * v7[])))
        return v8,v9,v10,v11,v2,v5,v12,v28,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26
    end
end)

# block kernel 26
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #G_T#12460 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#12460_stored#12467 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12515 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12518 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12545 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12548 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12464 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12465 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12501 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12502 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12531 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#12456 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#12474 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#12456_alt#12490 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ###frontier#12456_alt#12490_nnz_count#12494 :: FiberTensorFType(ElementLevelFType(fv=0)), #short_circuit#14251 :: ShortCircuitScalarFType(_fill_type=StaticFillFType(np.False_), _element_type=finch.bool), ####frontier#12456_alt#12490_nnz_count#12494_local#14317 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#12460_stored#12467, ##G_T#12460_stored#12470, ##G_T#12460_stored#12515, ##G_T#12460_stored#12518, ##G_T#12460_stored#12545, ##G_T#12460_stored#12548, ##frontier#12456_alt#12490, #G_T#12460, #G_stored#12464, #G_stored#12465, #G_stored#12501, #G_stored#12502, #G_stored#12531, #G_stored#12532, #frontier#12456, #frontier_alt#12474, G, frontier, level, level_idx, unvisited, ###frontier#12456_alt#12490_nnz_count#12494
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])), 1), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v22 = Finch.ShortCircuitScalar{false, Bool}()
        v23 = Finch.Scalar{0, Int64}(0)
        v24 = 1
        v25 = 1
        v26 = 1
    Finch.@finch_kernel function kernel_1081e80ce0a44e559d69a26e9fdf7c16(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26)
        v20 .= false
        v23 .= 0
        for v40 = 1:v24
            for v41 = 1:v26
                let v42 = v2[v41,v40]
                    if !isequal(v42,false)
                        v22 .= false
                        for v43 = 1:v25
                            v22[] <<Finch.logical_or>>= Finch.logical_and(Finch.logical_and(v0[Finch.follow(v43),v40],v1[v43,v41]),v42)
                        end
                        v20[v41,v40] <<Finch.logical_or>>= v22[]
                        v23[] += !isequal(v22[],false)
                    end
                end
            end
        end
        v21 .= 0
        v21[] := v23[]
        return v3,v4,v5,v6,v7,v8,v20,v1,v9,v10,v11,v12,v13,v14,v15,v16,v17,v0,v18,v19,v2,v21
    end
end)

# block kernel 27
# arguments: ###frontier#12456_alt#12490_stored#12550 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#12456_alt#12490_stored#12551 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#12456_alt#12490_size#12552 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#12456_alt#12490_size#12553 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#12460_stored#12467 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12515 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12518 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12545 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12548 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#12456_alt#12490 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#12460 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#12464 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12465 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12501 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12502 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12531 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#12456 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#12474 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#12456_use_dense#12540 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#12456_to_sparse#12554 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#12460_stored#12467, ##G_T#12460_stored#12470, ##G_T#12460_stored#12515, ##G_T#12460_stored#12518, ##G_T#12460_stored#12545, ##G_T#12460_stored#12548, ##frontier#12456_alt#12490, ##frontier#12456_to_sparse#12554, ##frontier#12456_use_dense#12540, #G_T#12460, #G_stored#12464, #G_stored#12465, #G_stored#12501, #G_stored#12502, #G_stored#12531, #G_stored#12532, #frontier#12456, #frontier_alt#12474, G, frontier, level, level_idx, unvisited
# reuses kernel_28f3591f50dd435ca92a0f364559a38c

# block kernel 28
# arguments: ##frontier#12456_alt#12490 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#12460_stored#12467 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12515 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12518 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12545 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12548 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#12456_use_dense#12540 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#12460 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#12464 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12465 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12501 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12502 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12531 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#12474 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#12456 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#12460_stored#12467, ##G_T#12460_stored#12470, ##G_T#12460_stored#12515, ##G_T#12460_stored#12518, ##G_T#12460_stored#12545, ##G_T#12460_stored#12548, ##frontier#12456_alt#12490, ##frontier#12456_use_dense#12540, #G_T#12460, #G_stored#12464, #G_stored#12465, #G_stored#12501, #G_stored#12502, #G_stored#12531, #G_stored#12532, #frontier#12456, #frontier_alt#12474, G, frontier, level, level_idx, unvisited
# reuses kernel_86a7eab6587e4c5899cce1d62f9f7add

# block kernel 29
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #G_T#12460 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#12460_stored#12467 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12515 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12518 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12545 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12548 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#12456_alt#12490 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#12456_use_dense#12540 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#12464 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12465 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12501 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12502 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12531 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#12474 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#12456 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #short_circuit#14320 :: ShortCircuitScalarFType(_fill_type=StaticFillFType(np.False_), _element_type=finch.bool)
# produces: ##G_T#12460_stored#12467, ##G_T#12460_stored#12470, ##G_T#12460_stored#12515, ##G_T#12460_stored#12518, ##G_T#12460_stored#12545, ##G_T#12460_stored#12548, ##frontier#12456_alt#12490, ##frontier#12456_use_dense#12540, #G_T#12460, #G_stored#12464, #G_stored#12465, #G_stored#12501, #G_stored#12502, #G_stored#12531, #G_stored#12532, #frontier#12456, #frontier_alt#12474, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])), 1), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v22 = Finch.ShortCircuitScalar{false, Bool}()
        v23 = 1
        v24 = 1
        v25 = 1
    Finch.@finch_kernel function kernel_c00c6f5860494801957240ca7e9f237e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25)
        v21 .= false
        for v39 = 1:v23
            for v40 = 1:v25
                let v41 = v2[v40,v39]
                    if !isequal(v41,false)
                        v22 .= false
                        for v42 = 1:v24
                            v22[] <<Finch.logical_or>>= Finch.logical_and(Finch.logical_and(v0[Finch.follow(v42),v39],v1[v42,v40]),v41)
                        end
                        if !isequal(v22[],false)
                            v21[v40,v39] <<Finch.logical_or>>= v22[]
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v1,v11,v12,v13,v14,v15,v16,v21,v17,v18,v0,v19,v20,v2
    end
end)

# block kernel 30
# arguments: ##frontier#12456_use_dense#12540 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#12460_stored#12467 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12515 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12518 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12545 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12548 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#12456_alt#12490 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#12460 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#12464 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12465 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12501 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12502 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12531 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#12456 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#12474 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#12456_in_dense#12493 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#12460_stored#12467, ##G_T#12460_stored#12470, ##G_T#12460_stored#12515, ##G_T#12460_stored#12518, ##G_T#12460_stored#12545, ##G_T#12460_stored#12548, ##frontier#12456_alt#12490, ##frontier#12456_in_dense#12493, #G_T#12460, #G_stored#12464, #G_stored#12465, #G_stored#12501, #G_stored#12502, #G_stored#12531, #G_stored#12532, #frontier#12456, #frontier_alt#12474, G, frontier, level, level_idx, unvisited
# reuses kernel_28a2178123b247bbbad55cc5b6878585

# block kernel 31
# arguments: ##frontier#12456_stored#12482 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#12456_stored#12483 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#12474_size#12480 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#12474_size#12481 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#12460_stored#12467 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12515 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12518 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12545 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12548 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#12456_alt#12490 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#12456_in_dense#12493 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#12460 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#12464 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12465 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12501 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12502 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12531 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#12456 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#12474 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_est#12484 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#12479 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#12460_stored#12467, ##G_T#12460_stored#12470, ##G_T#12460_stored#12515, ##G_T#12460_stored#12518, ##G_T#12460_stored#12545, ##G_T#12460_stored#12548, ##frontier#12456_alt#12490, ##frontier#12456_in_dense#12493, #G_T#12460, #G_stored#12464, #G_stored#12465, #G_stored#12501, #G_stored#12502, #G_stored#12531, #G_stored#12532, #frontier#12456, #frontier_alt#12474, #frontier_use_dense#12479, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])), 1), 1))
        v24 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v26 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v27 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
    Finch.@finch_kernel function kernel_4817a207275d4f58ad1eb0cb151e7044(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
        v26[] := min((max(v0[],1) * max(v1[],1)),(v2[] * v3[]))
        v27[] := (v26[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v27,v21,v22,v23,v24,v25
    end
end)

# block kernel 32
# arguments: ##frontier#12456_alt#12490 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#12460_stored#12467 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12515 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12518 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12545 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12548 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#12456_in_dense#12493 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#12460 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#12464 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12465 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12501 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12502 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12531 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#12456 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#12474 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier_alt#12474_nnz_count#12478 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier_alt#12474_nnz_count#12478_local#14780 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#12460_stored#12467, ##G_T#12460_stored#12470, ##G_T#12460_stored#12515, ##G_T#12460_stored#12518, ##G_T#12460_stored#12545, ##G_T#12460_stored#12548, ##frontier#12456_alt#12490, ##frontier#12456_in_dense#12493, #G_T#12460, #G_stored#12464, #G_stored#12465, #G_stored#12501, #G_stored#12502, #G_stored#12531, #G_stored#12532, #frontier#12456, #frontier_alt#12474, G, frontier, level, level_idx, unvisited, ##frontier_alt#12474_nnz_count#12478
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])), 1), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v22 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v23 = Finch.Scalar{0, Int64}(0)
        v24 = 1
        v25 = 1
    Finch.@finch_kernel function kernel_2a70f78a7f4a4b86b13c514f33fdad32(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25)
        v21 .= false
        v23 .= 0
        for v40 = 1:v24
            for v41 = 1:v25
                let v42 = v0[v41,v40]
                    v21[v41,v40] <<Finch.initwrite(false)>>= v42
                    v23[] += !isequal(v42,false)
                end
            end
        end
        v22 .= 0
        v22[] := v23[]
        return v1,v2,v3,v4,v5,v6,v0,v7,v8,v9,v10,v11,v12,v13,v14,v15,v21,v16,v17,v18,v19,v20,v22
    end
end)

# block kernel 33
# arguments: ##frontier_alt#12474_stored#12485 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#12474_stored#12486 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#12474_size#12487 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#12474_size#12488 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#12460_stored#12467 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12515 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12518 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12545 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12548 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#12456_alt#12490 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#12456_in_dense#12493 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#12460 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#12464 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12465 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12501 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12502 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12531 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#12456 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#12474 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#12479 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#12489 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#12460_stored#12467, ##G_T#12460_stored#12470, ##G_T#12460_stored#12515, ##G_T#12460_stored#12518, ##G_T#12460_stored#12545, ##G_T#12460_stored#12548, ##frontier#12456_alt#12490, ##frontier#12456_in_dense#12493, #G_T#12460, #G_stored#12464, #G_stored#12465, #G_stored#12501, #G_stored#12502, #G_stored#12531, #G_stored#12532, #frontier#12456, #frontier_alt#12474, #frontier_to_sparse#12489, #frontier_use_dense#12479, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])), 1), 1))
        v24 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v26 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v27 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
    Finch.@finch_kernel function kernel_39ae48785631436ca7019b7f88256997(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
        v26[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v27 .= false
        v27[] <<Finch.initwrite(false)>>= iszero(v26[])
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v27,v26,v21,v22,v23,v24,v25
    end
end)

# block kernel 34
# arguments: ##frontier#12456_alt#12490 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#12460_stored#12467 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12515 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12518 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12545 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12548 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#12456_in_dense#12493 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#12460 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#12464 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12465 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12501 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12502 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12531 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#12456 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#12474 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#12479 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#12460_stored#12467, ##G_T#12460_stored#12470, ##G_T#12460_stored#12515, ##G_T#12460_stored#12518, ##G_T#12460_stored#12545, ##G_T#12460_stored#12548, ##frontier#12456_alt#12490, ##frontier#12456_in_dense#12493, #G_T#12460, #G_stored#12464, #G_stored#12465, #G_stored#12501, #G_stored#12502, #G_stored#12531, #G_stored#12532, #frontier#12456, #frontier_alt#12474, #frontier_use_dense#12479, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])), 1), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v23 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_c12c34414d644b58bd4ea7755d65a055(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v22 .= false
        for v39 = 1:v23
            for v40 = 1:v24
                let v41 = v0[v40,v39]
                    if !isequal(v41,false)
                        v22[v40,v39] <<Finch.initwrite(false)>>= v41
                    end
                end
            end
        end
        return v1,v2,v3,v4,v5,v6,v0,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v22,v19,v20,v21
    end
end)

# block kernel 35
# arguments: ##frontier#12456_alt#12490 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#12460_stored#12467 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12515 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12518 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12545 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12548 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#12456_in_dense#12493 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#12460 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#12464 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12465 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12501 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12502 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12531 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#12456 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#12474 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#12479 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#12460_stored#12467, ##G_T#12460_stored#12470, ##G_T#12460_stored#12515, ##G_T#12460_stored#12518, ##G_T#12460_stored#12545, ##G_T#12460_stored#12548, ##frontier#12456_alt#12490, ##frontier#12456_in_dense#12493, #G_T#12460, #G_stored#12464, #G_stored#12465, #G_stored#12501, #G_stored#12502, #G_stored#12531, #G_stored#12532, #frontier#12456, #frontier_alt#12474, #frontier_use_dense#12479, G, frontier, level, level_idx, unvisited
# reuses kernel_c12c34414d644b58bd4ea7755d65a055

# block kernel 36
# arguments: ##frontier#12456_stored#12482 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#12456_stored#12483 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#12474_size#12480 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#12474_size#12481 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#12460_stored#12467 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12515 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12518 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12545 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12548 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#12456_alt#12490 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#12456_in_dense#12493 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#12460 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#12464 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12465 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12501 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12502 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12531 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#12456 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#12474 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_est#12484 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#12479 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#12460_stored#12467, ##G_T#12460_stored#12470, ##G_T#12460_stored#12515, ##G_T#12460_stored#12518, ##G_T#12460_stored#12545, ##G_T#12460_stored#12548, ##frontier#12456_alt#12490, ##frontier#12456_in_dense#12493, #G_T#12460, #G_stored#12464, #G_stored#12465, #G_stored#12501, #G_stored#12502, #G_stored#12531, #G_stored#12532, #frontier#12456, #frontier_alt#12474, #frontier_use_dense#12479, G, frontier, level, level_idx, unvisited
# reuses kernel_4817a207275d4f58ad1eb0cb151e7044

# block kernel 37
# arguments: #frontier#12456 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#12460_stored#12467 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12515 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12518 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12545 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12548 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#12456_alt#12490 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#12456_in_dense#12493 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#12460 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#12464 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12465 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12501 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12502 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12531 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#12474 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier_alt#12474_nnz_count#12478 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier_alt#12474_nnz_count#12478_local#15119 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#12460_stored#12467, ##G_T#12460_stored#12470, ##G_T#12460_stored#12515, ##G_T#12460_stored#12518, ##G_T#12460_stored#12545, ##G_T#12460_stored#12548, ##frontier#12456_alt#12490, ##frontier#12456_in_dense#12493, #G_T#12460, #G_stored#12464, #G_stored#12465, #G_stored#12501, #G_stored#12502, #G_stored#12531, #G_stored#12532, #frontier#12456, #frontier_alt#12474, G, frontier, level, level_idx, unvisited, ##frontier_alt#12474_nnz_count#12478
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])), 1), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v22 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v23 = Finch.Scalar{0, Int64}(0)
        v24 = 1
        v25 = 1
    Finch.@finch_kernel function kernel_8f1ccae7630f452fba274dfa88e18254(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25)
        v21 .= false
        v23 .= 0
        for v40 = 1:v24
            for v41 = 1:v25
                let v42 = v0[v41,v40]
                    v21[v41,v40] <<Finch.initwrite(false)>>= v42
                    v23[] += !isequal(v42,false)
                end
            end
        end
        v22 .= 0
        v22[] := v23[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v0,v21,v16,v17,v18,v19,v20,v22
    end
end)

# block kernel 38
# arguments: ##frontier_alt#12474_stored#12485 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#12474_stored#12486 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#12474_size#12487 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#12474_size#12488 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#12460_stored#12467 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12515 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12518 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12545 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12548 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#12456_alt#12490 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#12456_in_dense#12493 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#12460 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#12464 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12465 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12501 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12502 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12531 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#12456 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#12474 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#12479 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#12489 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#12460_stored#12467, ##G_T#12460_stored#12470, ##G_T#12460_stored#12515, ##G_T#12460_stored#12518, ##G_T#12460_stored#12545, ##G_T#12460_stored#12548, ##frontier#12456_alt#12490, ##frontier#12456_in_dense#12493, #G_T#12460, #G_stored#12464, #G_stored#12465, #G_stored#12501, #G_stored#12502, #G_stored#12531, #G_stored#12532, #frontier#12456, #frontier_alt#12474, #frontier_to_sparse#12489, #frontier_use_dense#12479, G, frontier, level, level_idx, unvisited
# reuses kernel_39ae48785631436ca7019b7f88256997

# block kernel 39
# arguments: #frontier_alt#12474 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#12460_stored#12467 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12515 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12518 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12545 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12548 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#12456_alt#12490 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#12456_in_dense#12493 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#12460 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#12464 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12465 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12501 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12502 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12531 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#12456 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#12479 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#12460_stored#12467, ##G_T#12460_stored#12470, ##G_T#12460_stored#12515, ##G_T#12460_stored#12518, ##G_T#12460_stored#12545, ##G_T#12460_stored#12548, ##frontier#12456_alt#12490, ##frontier#12456_in_dense#12493, #G_T#12460, #G_stored#12464, #G_stored#12465, #G_stored#12501, #G_stored#12502, #G_stored#12531, #G_stored#12532, #frontier#12456, #frontier_alt#12474, #frontier_use_dense#12479, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])), 1), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v23 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_1a619425b1a74b75be84dfb30f9aeaa7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v22 .= false
        for v39 = 1:v23
            for v40 = 1:v24
                let v41 = v0[v40,v39]
                    if !isequal(v41,false)
                        v22[v40,v39] <<Finch.initwrite(false)>>= v41
                    end
                end
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v0,v17,v18,v22,v19,v20,v21
    end
end)

# block kernel 40
# arguments: #frontier#12456 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#12460_stored#12467 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12515 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12518 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12545 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12548 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#12456_alt#12490 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#12456_in_dense#12493 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#12460 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#12464 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12465 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12501 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12502 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12531 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#12474 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#12479 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#12460_stored#12467, ##G_T#12460_stored#12470, ##G_T#12460_stored#12515, ##G_T#12460_stored#12518, ##G_T#12460_stored#12545, ##G_T#12460_stored#12548, ##frontier#12456_alt#12490, ##frontier#12456_in_dense#12493, #G_T#12460, #G_stored#12464, #G_stored#12465, #G_stored#12501, #G_stored#12502, #G_stored#12531, #G_stored#12532, #frontier#12456, #frontier_alt#12474, #frontier_use_dense#12479, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])), 1), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v23 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_d8f7fe4f24764e7590a2937555a9fa0b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v22 .= false
        for v39 = 1:v23
            for v40 = 1:v24
                let v41 = v0[v40,v39]
                    if !isequal(v41,false)
                        v22[v40,v39] <<Finch.initwrite(false)>>= v41
                    end
                end
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v0,v16,v17,v18,v22,v19,v20,v21
    end
end)

# block kernel 41
# arguments: #frontier_use_dense#12479 :: FiberTensorFType(ElementLevelFType(fv=False)), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#12460_stored#12467 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12515 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12518 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12545 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12548 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#12456_alt#12490 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#12456_in_dense#12493 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#12460 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#12464 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12465 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12501 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12502 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12531 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#12456 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#12474 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#12477 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#12460_stored#12467, ##G_T#12460_stored#12470, ##G_T#12460_stored#12515, ##G_T#12460_stored#12518, ##G_T#12460_stored#12545, ##G_T#12460_stored#12548, ##frontier#12456_alt#12490, ##frontier#12456_in_dense#12493, #G_T#12460, #G_stored#12464, #G_stored#12465, #G_stored#12501, #G_stored#12502, #G_stored#12531, #G_stored#12532, #frontier#12456, #frontier_alt#12474, #frontier_in_dense#12477, #frontier_use_dense#12479, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])), 1), 1))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v23 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
    Finch.@finch_kernel function kernel_d591aa55656743d894548db5104a02ce(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v23 .= false
        v23[] <<Finch.initwrite(false)>>= v0[]
        v1[] += 1
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v23,v0,v19,v20,v21,v1,v22
    end
end)

# block kernel 42
# arguments: #frontier_alt#12474 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#12460_stored#12467 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12515 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12518 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12545 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12548 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#12456_alt#12490 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#12456_in_dense#12493 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#12460 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#12464 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12465 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12501 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12502 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12531 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#12456 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#12477 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #nonempty_local#15388 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#12460_stored#12467, ##G_T#12460_stored#12470, ##G_T#12460_stored#12515, ##G_T#12460_stored#12518, ##G_T#12460_stored#12545, ##G_T#12460_stored#12548, ##frontier#12456_alt#12490, ##frontier#12456_in_dense#12493, #G_T#12460, #G_stored#12464, #G_stored#12465, #G_stored#12501, #G_stored#12502, #G_stored#12531, #G_stored#12532, #frontier#12456, #frontier_alt#12474, #frontier_in_dense#12477, G, frontier, level, level_idx, nonempty, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])), 1), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v23 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v24 = Finch.Scalar{false, Bool}(false)
        v25 = 1
        v26 = 1
    Finch.@finch_kernel function kernel_813810ffa9df44ecb4957539ade1abbf(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26)
        v24 .= false
        for v41 = 1:v25
            for v42 = 1:v26
                v24[] <<Finch.logical_or>>= v0[v42,v41]
            end
        end
        v23 .= false
        v23[] := v24[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v0,v17,v18,v19,v20,v21,v23,v22
    end
end)

# block kernel 43
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#12460_stored#12467 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12515 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12518 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12545 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#12460_stored#12548 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#12456_alt#12490 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#12456_in_dense#12493 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#12460 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#12464 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12465 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12501 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12502 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12531 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#12456 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#12474 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#12477 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #nonempty_local#15457 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#12460_stored#12467, ##G_T#12460_stored#12470, ##G_T#12460_stored#12515, ##G_T#12460_stored#12518, ##G_T#12460_stored#12545, ##G_T#12460_stored#12548, ##frontier#12456_alt#12490, ##frontier#12456_in_dense#12493, #G_T#12460, #G_stored#12464, #G_stored#12465, #G_stored#12501, #G_stored#12502, #G_stored#12531, #G_stored#12532, #frontier#12456, #frontier_alt#12474, #frontier_in_dense#12477, G, frontier, level, level_idx, nonempty, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])), 1), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v23 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v24 = Finch.Scalar{false, Bool}(false)
        v25 = 1
        v26 = 1
    Finch.@finch_kernel function kernel_28d3aedc7abb45f5a6c0ce16ff95bfa0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26)
        v24 .= false
        for v41 = 1:v25
            for v42 = 1:v26
                v24[] <<Finch.logical_or>>= v0[v42,v41]
            end
        end
        v23 .= false
        v23[] := v24[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v0,v20,v21,v23,v22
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
    local nS0, nG0, level, unvisited, _unvisited_nnz_count_12468, frontier, level_idx, nonempty, __unvisited_nnz_count_12468_local_12585, _init_arg_12457, _init_arg_12458, _frontier_12456, _G_T_12460, _G_stored_12464, _G_stored_12465, __G_T_12460_stored_12467, __G_T_12460_stored_12470, _init_arg_12475, _init_arg_12476, _frontier_alt_12474, __frontier_alt_12474_nnz_count_12478, _frontier_in_dense_12477, _init_arg_12491, _init_arg_12492, __frontier_12456_alt_12490, ___frontier_12456_alt_12490_nnz_count_12494, __frontier_12456_in_dense_12493, _G_stored_12501, _G_stored_12502, __G_T_12460_stored_12515, __G_T_12460_stored_12518, _G_stored_12531, _G_stored_12532, __G_T_12460_stored_12545, __G_T_12460_stored_12548, _unvisited_nnz_delta_12678, _level_idx_local_12747, __unvisited_nnz_delta_12678_local_12750, _frontier_stored_12461, _unvisited_stored_12462, _frontier_stored_12463, _unvisited_size_12466, _unvisited_stored_12469, _push_pull_cost_12471, _push_pull_cost_12472, _push_pull_condition_12473, ___frontier_12456_alt_12490_size_12496, ___frontier_12456_alt_12490_size_12497, __frontier_alt_12474_stored_12498, _unvisited_stored_12499, __frontier_alt_12474_stored_12500, _unvisited_size_12503, __frontier_12456_est_12504, __frontier_12456_use_dense_12495, ____frontier_12456_alt_12490_nnz_count_12494_local_13041, ___frontier_12456_alt_12490_stored_12505, ___frontier_12456_alt_12490_stored_12506, ___frontier_12456_alt_12490_size_12507, ___frontier_12456_alt_12490_size_12508, __frontier_12456_to_sparse_12509, ___frontier_12456_alt_12490_size_12511, ___frontier_12456_alt_12490_size_12512, __frontier_alt_12474_stored_12513, _unvisited_stored_12514, _unvisited_stored_12516, __frontier_alt_12474_size_12517, __frontier_12456_est_12519, __frontier_12456_use_dense_12510, _short_circuit_13375, ____frontier_12456_alt_12490_nnz_count_12494_local_13441, ___frontier_12456_alt_12490_stored_12520, ___frontier_12456_alt_12490_stored_12521, ___frontier_12456_alt_12490_size_12522, ___frontier_12456_alt_12490_size_12523, __frontier_12456_to_sparse_12524, _short_circuit_13444, _unvisited_nnz_delta_12753, _level_idx_local_12822, __unvisited_nnz_delta_12753_local_12825, ___frontier_12456_alt_12490_size_12526, ___frontier_12456_alt_12490_size_12527, _frontier_stored_12528, _unvisited_stored_12529, _frontier_stored_12530, _unvisited_size_12533, __frontier_12456_est_12534, __frontier_12456_use_dense_12525, ____frontier_12456_alt_12490_nnz_count_12494_local_13917, ___frontier_12456_alt_12490_stored_12535, ___frontier_12456_alt_12490_stored_12536, ___frontier_12456_alt_12490_size_12537, ___frontier_12456_alt_12490_size_12538, __frontier_12456_to_sparse_12539, ___frontier_12456_alt_12490_size_12541, ___frontier_12456_alt_12490_size_12542, _frontier_stored_12543, _unvisited_stored_12544, _unvisited_stored_12546, _frontier_stored_12547, __frontier_12456_est_12549, __frontier_12456_use_dense_12540, _short_circuit_14251, ____frontier_12456_alt_12490_nnz_count_12494_local_14317, ___frontier_12456_alt_12490_stored_12550, ___frontier_12456_alt_12490_stored_12551, ___frontier_12456_alt_12490_size_12552, ___frontier_12456_alt_12490_size_12553, __frontier_12456_to_sparse_12554, _short_circuit_14320, __frontier_alt_12474_size_12480, __frontier_alt_12474_size_12481, __frontier_12456_stored_12482, __frontier_12456_stored_12483, _frontier_est_12484, _frontier_use_dense_12479, ___frontier_alt_12474_nnz_count_12478_local_14780, __frontier_alt_12474_stored_12485, __frontier_alt_12474_stored_12486, __frontier_alt_12474_size_12487, __frontier_alt_12474_size_12488, _frontier_to_sparse_12489, ___frontier_alt_12474_nnz_count_12478_local_15119, _nonempty_local_15388, _nonempty_local_15457
    glam_args = (G, S, )
    nS0 = glam_size(S, 0)
    nG0 = glam_size(G, 0)
    level = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, glam_buffer(fill(Int64(0), Int(nS0[]) * Int(nG0[])))), Int(nG0[])), Int(nS0[])))
    unvisited = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, glam_buffer(fill(Bool(false), Int(nS0[]) * Int(nG0[])))), Int(nG0[])), Int(nS0[])))
    nG0 = glam_release!(nG0, glam_args)
    nS0 = glam_release!(nS0, glam_args)
    _unvisited_nnz_count_12468 = Finch.Tensor(Finch.ElementLevel(0, glam_buffer(fill(Int64(0), 1))))
    _unvisited_nnz_count_12468 = glam_release!(_unvisited_nnz_count_12468, glam_args)
    frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(S, 0), finch_size(S, 1), ))
    level_idx = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    _unvisited_nnz_count_12468 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    __unvisited_nnz_count_12468_local_12585 = Finch.Scalar{0, Int64}(0)
    (G, frontier, level, level_idx, nonempty, unvisited, _unvisited_nnz_count_12468, ) = kernel_53496ec7ce9b4b4080ffcd138f92fbb7(S, unvisited, G, level, frontier, level_idx, nonempty, _unvisited_nnz_count_12468, __unvisited_nnz_count_12468_local_12585, finch_size(S, 0), finch_size(S, 1), finch_size(unvisited, 0), finch_size(unvisited, 1))
    __unvisited_nnz_count_12468_local_12585 = glam_release!(__unvisited_nnz_count_12468_local_12585, glam_args)
    _init_arg_12457 = glam_size(frontier, 0)
    _init_arg_12458 = glam_size(frontier, 1)
    _frontier_12456 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, glam_buffer(fill(Bool(false), Int(_init_arg_12457[]) * Int(_init_arg_12458[])))), Int(_init_arg_12458[]), glam_index_buffer(zeros(Int64, Int(_init_arg_12457[]) + 1)), glam_buffer(zeros(Bool, Int(_init_arg_12457[]) * Int(_init_arg_12458[]))), glam_index_buffer(Int64[])), Int(_init_arg_12457[])))
    _init_arg_12457 = glam_release!(_init_arg_12457, glam_args)
    _init_arg_12458 = glam_release!(_init_arg_12458, glam_args)
    _G_T_12460 = glam_transpose(G, (1, 0,))
    _G_stored_12464 = glam_dimension_size(G, 0)
    _G_stored_12465 = glam_dimension_size(G, 1)
    __G_T_12460_stored_12467 = glam_dimension_size(_G_T_12460, 0)
    __G_T_12460_stored_12470 = glam_dimension_size(_G_T_12460, 1)
    _init_arg_12475 = glam_size(frontier, 0)
    _init_arg_12476 = glam_size(frontier, 1)
    _frontier_alt_12474 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, glam_buffer(fill(Bool(false), Int(_init_arg_12475[]) * Int(_init_arg_12476[])))), Int(_init_arg_12476[])), Int(_init_arg_12475[])))
    _init_arg_12475 = glam_release!(_init_arg_12475, glam_args)
    _init_arg_12476 = glam_release!(_init_arg_12476, glam_args)
    __frontier_alt_12474_nnz_count_12478 = Finch.Tensor(Finch.ElementLevel(0, glam_buffer(fill(Int64(0), 1))))
    _frontier_in_dense_12477 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__G_T_12460_stored_12467, __G_T_12460_stored_12470, _G_T_12460, _G_stored_12464, _G_stored_12465, _frontier_12456, _frontier_alt_12474, _frontier_in_dense_12477, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_c338ff71ac9148f1ba214f5c0085eb29(__G_T_12460_stored_12467, __G_T_12460_stored_12470, _G_T_12460, _G_stored_12464, _G_stored_12465, _frontier_12456, _frontier_alt_12474, G, frontier, level, level_idx, nonempty, unvisited, _frontier_in_dense_12477)
    _init_arg_12491 = glam_size(_frontier_12456, 0)
    _init_arg_12492 = glam_size(_frontier_12456, 1)
    __frontier_12456_alt_12490 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, glam_buffer(fill(Bool(false), Int(_init_arg_12491[]) * Int(_init_arg_12492[])))), Int(_init_arg_12492[])), Int(_init_arg_12491[])))
    _init_arg_12491 = glam_release!(_init_arg_12491, glam_args)
    _init_arg_12492 = glam_release!(_init_arg_12492, glam_args)
    ___frontier_12456_alt_12490_nnz_count_12494 = Finch.Tensor(Finch.ElementLevel(0, glam_buffer(fill(Int64(0), 1))))
    __frontier_12456_in_dense_12493 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__G_T_12460_stored_12467, __G_T_12460_stored_12470, __frontier_12456_alt_12490, __frontier_12456_in_dense_12493, _G_T_12460, _G_stored_12464, _G_stored_12465, _frontier_12456, _frontier_alt_12474, _frontier_in_dense_12477, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_1ea5a29517b7458d94894e13d2a4a011(__G_T_12460_stored_12467, __G_T_12460_stored_12470, __frontier_12456_alt_12490, _G_T_12460, _G_stored_12464, _G_stored_12465, _frontier_12456, _frontier_alt_12474, _frontier_in_dense_12477, G, frontier, level, level_idx, nonempty, unvisited, __frontier_12456_in_dense_12493)
    _G_stored_12501 = glam_dimension_size(G, 0)
    _G_stored_12502 = glam_dimension_size(G, 1)
    __G_T_12460_stored_12515 = glam_dimension_size(_G_T_12460, 0)
    __G_T_12460_stored_12518 = glam_dimension_size(_G_T_12460, 1)
    _G_stored_12531 = glam_dimension_size(G, 0)
    _G_stored_12532 = glam_dimension_size(G, 1)
    __G_T_12460_stored_12545 = glam_dimension_size(_G_T_12460, 0)
    __G_T_12460_stored_12548 = glam_dimension_size(_G_T_12460, 1)
    while nonempty[]
        nonempty = glam_release!(nonempty, glam_args)
        __frontier_12456_in_dense_12493 = glam_release!(__frontier_12456_in_dense_12493, glam_args)
        if _frontier_in_dense_12477[]
            _frontier_in_dense_12477 = glam_release!(_frontier_in_dense_12477, glam_args)
            _unvisited_nnz_delta_12678 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            _level_idx_local_12747 = Finch.Scalar{0, Int64}(0)
            __unvisited_nnz_delta_12678_local_12750 = Finch.Scalar{0, Int64}(0)
            (__G_T_12460_stored_12467, __G_T_12460_stored_12470, __G_T_12460_stored_12515, __G_T_12460_stored_12518, __G_T_12460_stored_12545, __G_T_12460_stored_12548, __frontier_12456_alt_12490, _G_T_12460, _G_stored_12464, _G_stored_12465, _G_stored_12501, _G_stored_12502, _G_stored_12531, _G_stored_12532, _frontier_12456, _frontier_alt_12474, G, frontier, level, level_idx, unvisited, _unvisited_nnz_count_12468, ) = kernel_ab62f4a7586047fa9686f1a96328bee2(level, _frontier_alt_12474, level_idx, unvisited, __G_T_12460_stored_12467, __G_T_12460_stored_12470, __G_T_12460_stored_12515, __G_T_12460_stored_12518, __G_T_12460_stored_12545, __G_T_12460_stored_12548, __frontier_12456_alt_12490, _G_T_12460, _G_stored_12464, _G_stored_12465, _G_stored_12501, _G_stored_12502, _G_stored_12531, _G_stored_12532, _frontier_12456, G, frontier, _unvisited_nnz_count_12468, _unvisited_nnz_delta_12678, _level_idx_local_12747, __unvisited_nnz_delta_12678_local_12750, finch_size(level, 0), finch_size(level, 1))
            __unvisited_nnz_delta_12678_local_12750 = glam_release!(__unvisited_nnz_delta_12678_local_12750, glam_args)
            _level_idx_local_12747 = glam_release!(_level_idx_local_12747, glam_args)
            _unvisited_nnz_delta_12678 = glam_release!(_unvisited_nnz_delta_12678, glam_args)
            _frontier_stored_12461 = glam_nnz(_frontier_alt_12474, __frontier_alt_12474_nnz_count_12478, 0)
            _unvisited_stored_12462 = glam_nnz(unvisited, _unvisited_nnz_count_12468, 0)
            _frontier_stored_12463 = glam_nnz(_frontier_alt_12474, __frontier_alt_12474_nnz_count_12478, 1)
            _unvisited_size_12466 = glam_size(unvisited, 1)
            _unvisited_stored_12469 = glam_nnz(unvisited, _unvisited_nnz_count_12468, 1)
            _push_pull_cost_12471 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _push_pull_cost_12472 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _push_pull_condition_12473 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_12460_stored_12467, __G_T_12460_stored_12470, __G_T_12460_stored_12515, __G_T_12460_stored_12518, __G_T_12460_stored_12545, __G_T_12460_stored_12548, __frontier_12456_alt_12490, _G_T_12460, _G_stored_12464, _G_stored_12465, _G_stored_12501, _G_stored_12502, _G_stored_12531, _G_stored_12532, _frontier_12456, _frontier_alt_12474, _push_pull_condition_12473, G, frontier, level, level_idx, unvisited, ) = kernel_18f7b2b931aa4f3b8526afb9c0c05e0e(_frontier_stored_12461, _unvisited_stored_12462, _frontier_stored_12463, _G_stored_12464, _G_stored_12465, _unvisited_size_12466, __G_T_12460_stored_12467, _unvisited_stored_12469, __G_T_12460_stored_12470, __G_T_12460_stored_12515, __G_T_12460_stored_12518, __G_T_12460_stored_12545, __G_T_12460_stored_12548, __frontier_12456_alt_12490, _G_T_12460, _G_stored_12501, _G_stored_12502, _G_stored_12531, _G_stored_12532, _frontier_12456, _frontier_alt_12474, G, frontier, level, level_idx, unvisited, _push_pull_cost_12471, _push_pull_cost_12472, _push_pull_condition_12473)
            _frontier_stored_12461 = glam_release!(_frontier_stored_12461, glam_args)
            _frontier_stored_12463 = glam_release!(_frontier_stored_12463, glam_args)
            _push_pull_cost_12471 = glam_release!(_push_pull_cost_12471, glam_args)
            _push_pull_cost_12472 = glam_release!(_push_pull_cost_12472, glam_args)
            _unvisited_size_12466 = glam_release!(_unvisited_size_12466, glam_args)
            _unvisited_stored_12462 = glam_release!(_unvisited_stored_12462, glam_args)
            _unvisited_stored_12469 = glam_release!(_unvisited_stored_12469, glam_args)
            if _push_pull_condition_12473[]
                _push_pull_condition_12473 = glam_release!(_push_pull_condition_12473, glam_args)
                ___frontier_12456_alt_12490_size_12496 = glam_size(__frontier_12456_alt_12490, 0)
                ___frontier_12456_alt_12490_size_12497 = glam_size(__frontier_12456_alt_12490, 1)
                __frontier_alt_12474_stored_12498 = glam_nnz(_frontier_alt_12474, __frontier_alt_12474_nnz_count_12478, 0)
                _unvisited_stored_12499 = glam_nnz(unvisited, _unvisited_nnz_count_12468, 0)
                __frontier_alt_12474_stored_12500 = glam_nnz(_frontier_alt_12474, __frontier_alt_12474_nnz_count_12478, 1)
                _unvisited_size_12503 = glam_size(unvisited, 1)
                __frontier_12456_est_12504 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __frontier_12456_use_dense_12495 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_12460_stored_12467, __G_T_12460_stored_12470, __G_T_12460_stored_12515, __G_T_12460_stored_12518, __G_T_12460_stored_12545, __G_T_12460_stored_12548, __frontier_12456_alt_12490, __frontier_12456_use_dense_12495, _G_T_12460, _G_stored_12464, _G_stored_12465, _G_stored_12501, _G_stored_12502, _G_stored_12531, _G_stored_12532, _frontier_12456, _frontier_alt_12474, G, frontier, level, level_idx, unvisited, ) = kernel_096f2a45ad3442dfad139d7a205f9aa4(__frontier_alt_12474_stored_12498, _unvisited_stored_12499, __frontier_alt_12474_stored_12500, _G_stored_12501, _G_stored_12502, _unvisited_size_12503, ___frontier_12456_alt_12490_size_12496, ___frontier_12456_alt_12490_size_12497, __G_T_12460_stored_12467, __G_T_12460_stored_12470, __G_T_12460_stored_12515, __G_T_12460_stored_12518, __G_T_12460_stored_12545, __G_T_12460_stored_12548, __frontier_12456_alt_12490, _G_T_12460, _G_stored_12464, _G_stored_12465, _G_stored_12531, _G_stored_12532, _frontier_12456, _frontier_alt_12474, G, frontier, level, level_idx, unvisited, __frontier_12456_est_12504, __frontier_12456_use_dense_12495)
                ___frontier_12456_alt_12490_size_12496 = glam_release!(___frontier_12456_alt_12490_size_12496, glam_args)
                ___frontier_12456_alt_12490_size_12497 = glam_release!(___frontier_12456_alt_12490_size_12497, glam_args)
                __frontier_12456_est_12504 = glam_release!(__frontier_12456_est_12504, glam_args)
                __frontier_alt_12474_stored_12498 = glam_release!(__frontier_alt_12474_stored_12498, glam_args)
                __frontier_alt_12474_stored_12500 = glam_release!(__frontier_alt_12474_stored_12500, glam_args)
                _unvisited_size_12503 = glam_release!(_unvisited_size_12503, glam_args)
                _unvisited_stored_12499 = glam_release!(_unvisited_stored_12499, glam_args)
                if __frontier_12456_use_dense_12495[]
                    ___frontier_12456_alt_12490_nnz_count_12494 = glam_release!(___frontier_12456_alt_12490_nnz_count_12494, glam_args)
                    __frontier_12456_alt_12490 = glam_release!(__frontier_12456_alt_12490, glam_args)
                    __frontier_12456_alt_12490 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_frontier_alt_12474, 0), finch_size(G, 1), ))
                    ___frontier_12456_alt_12490_nnz_count_12494 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    ____frontier_12456_alt_12490_nnz_count_12494_local_13041 = Finch.Scalar{0, Int64}(0)
                    (__G_T_12460_stored_12467, __G_T_12460_stored_12470, __G_T_12460_stored_12515, __G_T_12460_stored_12518, __G_T_12460_stored_12545, __G_T_12460_stored_12548, __frontier_12456_alt_12490, _G_T_12460, _G_stored_12464, _G_stored_12465, _G_stored_12501, _G_stored_12502, _G_stored_12531, _G_stored_12532, _frontier_12456, _frontier_alt_12474, G, frontier, level, level_idx, unvisited, ___frontier_12456_alt_12490_nnz_count_12494, ) = kernel_8b273bb43d124302af9f8cfe2e733b42(_frontier_alt_12474, G, unvisited, __G_T_12460_stored_12467, __G_T_12460_stored_12470, __G_T_12460_stored_12515, __G_T_12460_stored_12518, __G_T_12460_stored_12545, __G_T_12460_stored_12548, _G_T_12460, _G_stored_12464, _G_stored_12465, _G_stored_12501, _G_stored_12502, _G_stored_12531, _G_stored_12532, _frontier_12456, frontier, level, level_idx, __frontier_12456_alt_12490, ___frontier_12456_alt_12490_nnz_count_12494, ____frontier_12456_alt_12490_nnz_count_12494_local_13041, finch_size(_frontier_alt_12474, 0), finch_size(_frontier_alt_12474, 1), finch_size(G, 1))
                    ____frontier_12456_alt_12490_nnz_count_12494_local_13041 = glam_release!(____frontier_12456_alt_12490_nnz_count_12494_local_13041, glam_args)
                    __frontier_12456_use_dense_12495 = glam_release!(__frontier_12456_use_dense_12495, glam_args)
                    ___frontier_12456_alt_12490_stored_12505 = glam_nnz(__frontier_12456_alt_12490, ___frontier_12456_alt_12490_nnz_count_12494, 0)
                    ___frontier_12456_alt_12490_stored_12506 = glam_nnz(__frontier_12456_alt_12490, ___frontier_12456_alt_12490_nnz_count_12494, 1)
                    ___frontier_12456_alt_12490_size_12507 = glam_size(__frontier_12456_alt_12490, 0)
                    ___frontier_12456_alt_12490_size_12508 = glam_size(__frontier_12456_alt_12490, 1)
                    __frontier_12456_use_dense_12495 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_12456_to_sparse_12509 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_12460_stored_12467, __G_T_12460_stored_12470, __G_T_12460_stored_12515, __G_T_12460_stored_12518, __G_T_12460_stored_12545, __G_T_12460_stored_12548, __frontier_12456_alt_12490, __frontier_12456_to_sparse_12509, __frontier_12456_use_dense_12495, _G_T_12460, _G_stored_12464, _G_stored_12465, _G_stored_12501, _G_stored_12502, _G_stored_12531, _G_stored_12532, _frontier_12456, _frontier_alt_12474, G, frontier, level, level_idx, unvisited, ) = kernel_28f3591f50dd435ca92a0f364559a38c(___frontier_12456_alt_12490_stored_12505, ___frontier_12456_alt_12490_stored_12506, ___frontier_12456_alt_12490_size_12507, ___frontier_12456_alt_12490_size_12508, __G_T_12460_stored_12467, __G_T_12460_stored_12470, __G_T_12460_stored_12515, __G_T_12460_stored_12518, __G_T_12460_stored_12545, __G_T_12460_stored_12548, __frontier_12456_alt_12490, _G_T_12460, _G_stored_12464, _G_stored_12465, _G_stored_12501, _G_stored_12502, _G_stored_12531, _G_stored_12532, _frontier_12456, _frontier_alt_12474, G, frontier, level, level_idx, unvisited, __frontier_12456_use_dense_12495, __frontier_12456_to_sparse_12509)
                    ___frontier_12456_alt_12490_size_12507 = glam_release!(___frontier_12456_alt_12490_size_12507, glam_args)
                    ___frontier_12456_alt_12490_size_12508 = glam_release!(___frontier_12456_alt_12490_size_12508, glam_args)
                    ___frontier_12456_alt_12490_stored_12505 = glam_release!(___frontier_12456_alt_12490_stored_12505, glam_args)
                    ___frontier_12456_alt_12490_stored_12506 = glam_release!(___frontier_12456_alt_12490_stored_12506, glam_args)
                    if __frontier_12456_to_sparse_12509[]
                        __frontier_12456_to_sparse_12509 = glam_release!(__frontier_12456_to_sparse_12509, glam_args)
                        _frontier_12456 = glam_release!(_frontier_12456, glam_args)
                        _frontier_12456 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_12456_alt_12490, 0), finch_size(__frontier_12456_alt_12490, 1), ))
                        (__G_T_12460_stored_12467, __G_T_12460_stored_12470, __G_T_12460_stored_12515, __G_T_12460_stored_12518, __G_T_12460_stored_12545, __G_T_12460_stored_12548, __frontier_12456_alt_12490, __frontier_12456_use_dense_12495, _G_T_12460, _G_stored_12464, _G_stored_12465, _G_stored_12501, _G_stored_12502, _G_stored_12531, _G_stored_12532, _frontier_12456, _frontier_alt_12474, G, frontier, level, level_idx, unvisited, ) = kernel_86a7eab6587e4c5899cce1d62f9f7add(__frontier_12456_alt_12490, __G_T_12460_stored_12467, __G_T_12460_stored_12470, __G_T_12460_stored_12515, __G_T_12460_stored_12518, __G_T_12460_stored_12545, __G_T_12460_stored_12548, __frontier_12456_use_dense_12495, _G_T_12460, _G_stored_12464, _G_stored_12465, _G_stored_12501, _G_stored_12502, _G_stored_12531, _G_stored_12532, _frontier_alt_12474, G, frontier, level, level_idx, unvisited, _frontier_12456, finch_size(__frontier_12456_alt_12490, 0), finch_size(__frontier_12456_alt_12490, 1))
                    else
                        __frontier_12456_to_sparse_12509 = glam_release!(__frontier_12456_to_sparse_12509, glam_args)
                    end
                else
                    _frontier_12456 = glam_release!(_frontier_12456, glam_args)
                    _frontier_12456 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_alt_12474, 0), finch_size(G, 1), ))
                    (__G_T_12460_stored_12467, __G_T_12460_stored_12470, __G_T_12460_stored_12515, __G_T_12460_stored_12518, __G_T_12460_stored_12545, __G_T_12460_stored_12548, __frontier_12456_alt_12490, __frontier_12456_use_dense_12495, _G_T_12460, _G_stored_12464, _G_stored_12465, _G_stored_12501, _G_stored_12502, _G_stored_12531, _G_stored_12532, _frontier_12456, _frontier_alt_12474, G, frontier, level, level_idx, unvisited, ) = kernel_7137e8aca2b841a78c8f8e661cf6cf79(_frontier_alt_12474, G, unvisited, __G_T_12460_stored_12467, __G_T_12460_stored_12470, __G_T_12460_stored_12515, __G_T_12460_stored_12518, __G_T_12460_stored_12545, __G_T_12460_stored_12548, __frontier_12456_alt_12490, __frontier_12456_use_dense_12495, _G_T_12460, _G_stored_12464, _G_stored_12465, _G_stored_12501, _G_stored_12502, _G_stored_12531, _G_stored_12532, frontier, level, level_idx, _frontier_12456, finch_size(_frontier_alt_12474, 0), finch_size(_frontier_alt_12474, 1), finch_size(G, 1))
                end
                __frontier_12456_in_dense_12493 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_12460_stored_12467, __G_T_12460_stored_12470, __G_T_12460_stored_12515, __G_T_12460_stored_12518, __G_T_12460_stored_12545, __G_T_12460_stored_12548, __frontier_12456_alt_12490, __frontier_12456_in_dense_12493, _G_T_12460, _G_stored_12464, _G_stored_12465, _G_stored_12501, _G_stored_12502, _G_stored_12531, _G_stored_12532, _frontier_12456, _frontier_alt_12474, G, frontier, level, level_idx, unvisited, ) = kernel_28a2178123b247bbbad55cc5b6878585(__frontier_12456_use_dense_12495, __G_T_12460_stored_12467, __G_T_12460_stored_12470, __G_T_12460_stored_12515, __G_T_12460_stored_12518, __G_T_12460_stored_12545, __G_T_12460_stored_12548, __frontier_12456_alt_12490, _G_T_12460, _G_stored_12464, _G_stored_12465, _G_stored_12501, _G_stored_12502, _G_stored_12531, _G_stored_12532, _frontier_12456, _frontier_alt_12474, G, frontier, level, level_idx, unvisited, __frontier_12456_in_dense_12493)
                __frontier_12456_use_dense_12495 = glam_release!(__frontier_12456_use_dense_12495, glam_args)
            else
                _push_pull_condition_12473 = glam_release!(_push_pull_condition_12473, glam_args)
                ___frontier_12456_alt_12490_size_12511 = glam_size(__frontier_12456_alt_12490, 0)
                ___frontier_12456_alt_12490_size_12512 = glam_size(__frontier_12456_alt_12490, 1)
                __frontier_alt_12474_stored_12513 = glam_nnz(_frontier_alt_12474, __frontier_alt_12474_nnz_count_12478, 0)
                _unvisited_stored_12514 = glam_nnz(unvisited, _unvisited_nnz_count_12468, 0)
                _unvisited_stored_12516 = glam_nnz(unvisited, _unvisited_nnz_count_12468, 1)
                __frontier_alt_12474_size_12517 = glam_size(_frontier_alt_12474, 1)
                __frontier_12456_est_12519 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __frontier_12456_use_dense_12510 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_12460_stored_12467, __G_T_12460_stored_12470, __G_T_12460_stored_12515, __G_T_12460_stored_12518, __G_T_12460_stored_12545, __G_T_12460_stored_12548, __frontier_12456_alt_12490, __frontier_12456_use_dense_12510, _G_T_12460, _G_stored_12464, _G_stored_12465, _G_stored_12501, _G_stored_12502, _G_stored_12531, _G_stored_12532, _frontier_12456, _frontier_alt_12474, G, frontier, level, level_idx, unvisited, ) = kernel_c102658a2eed4a4b853b36cb2c318665(__frontier_alt_12474_stored_12513, _unvisited_stored_12514, __G_T_12460_stored_12515, _unvisited_stored_12516, __frontier_alt_12474_size_12517, __G_T_12460_stored_12518, ___frontier_12456_alt_12490_size_12511, ___frontier_12456_alt_12490_size_12512, __G_T_12460_stored_12467, __G_T_12460_stored_12470, __G_T_12460_stored_12545, __G_T_12460_stored_12548, __frontier_12456_alt_12490, _G_T_12460, _G_stored_12464, _G_stored_12465, _G_stored_12501, _G_stored_12502, _G_stored_12531, _G_stored_12532, _frontier_12456, _frontier_alt_12474, G, frontier, level, level_idx, unvisited, __frontier_12456_est_12519, __frontier_12456_use_dense_12510)
                ___frontier_12456_alt_12490_size_12511 = glam_release!(___frontier_12456_alt_12490_size_12511, glam_args)
                ___frontier_12456_alt_12490_size_12512 = glam_release!(___frontier_12456_alt_12490_size_12512, glam_args)
                __frontier_12456_est_12519 = glam_release!(__frontier_12456_est_12519, glam_args)
                __frontier_alt_12474_size_12517 = glam_release!(__frontier_alt_12474_size_12517, glam_args)
                __frontier_alt_12474_stored_12513 = glam_release!(__frontier_alt_12474_stored_12513, glam_args)
                _unvisited_stored_12514 = glam_release!(_unvisited_stored_12514, glam_args)
                _unvisited_stored_12516 = glam_release!(_unvisited_stored_12516, glam_args)
                if __frontier_12456_use_dense_12510[]
                    ___frontier_12456_alt_12490_nnz_count_12494 = glam_release!(___frontier_12456_alt_12490_nnz_count_12494, glam_args)
                    __frontier_12456_alt_12490 = glam_release!(__frontier_12456_alt_12490, glam_args)
                    __frontier_12456_alt_12490 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_frontier_alt_12474, 0), finch_size(_G_T_12460, 0), ))
                    ___frontier_12456_alt_12490_nnz_count_12494 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    _short_circuit_13375 = Finch.ShortCircuitScalar{false, Bool}()
                    ____frontier_12456_alt_12490_nnz_count_12494_local_13441 = Finch.Scalar{0, Int64}(0)
                    (__G_T_12460_stored_12467, __G_T_12460_stored_12470, __G_T_12460_stored_12515, __G_T_12460_stored_12518, __G_T_12460_stored_12545, __G_T_12460_stored_12548, __frontier_12456_alt_12490, _G_T_12460, _G_stored_12464, _G_stored_12465, _G_stored_12501, _G_stored_12502, _G_stored_12531, _G_stored_12532, _frontier_12456, _frontier_alt_12474, G, frontier, level, level_idx, unvisited, ___frontier_12456_alt_12490_nnz_count_12494, ) = kernel_0244e66cb516484883b5a3283ec112db(_frontier_alt_12474, _G_T_12460, unvisited, __G_T_12460_stored_12467, __G_T_12460_stored_12470, __G_T_12460_stored_12515, __G_T_12460_stored_12518, __G_T_12460_stored_12545, __G_T_12460_stored_12548, _G_stored_12464, _G_stored_12465, _G_stored_12501, _G_stored_12502, _G_stored_12531, _G_stored_12532, _frontier_12456, G, frontier, level, level_idx, __frontier_12456_alt_12490, ___frontier_12456_alt_12490_nnz_count_12494, _short_circuit_13375, ____frontier_12456_alt_12490_nnz_count_12494_local_13441, finch_size(_frontier_alt_12474, 0), finch_size(_frontier_alt_12474, 1), finch_size(_G_T_12460, 0))
                    ____frontier_12456_alt_12490_nnz_count_12494_local_13441 = glam_release!(____frontier_12456_alt_12490_nnz_count_12494_local_13441, glam_args)
                    __frontier_12456_use_dense_12510 = glam_release!(__frontier_12456_use_dense_12510, glam_args)
                    _short_circuit_13375 = glam_release!(_short_circuit_13375, glam_args)
                    ___frontier_12456_alt_12490_stored_12520 = glam_nnz(__frontier_12456_alt_12490, ___frontier_12456_alt_12490_nnz_count_12494, 0)
                    ___frontier_12456_alt_12490_stored_12521 = glam_nnz(__frontier_12456_alt_12490, ___frontier_12456_alt_12490_nnz_count_12494, 1)
                    ___frontier_12456_alt_12490_size_12522 = glam_size(__frontier_12456_alt_12490, 0)
                    ___frontier_12456_alt_12490_size_12523 = glam_size(__frontier_12456_alt_12490, 1)
                    __frontier_12456_use_dense_12510 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_12456_to_sparse_12524 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_12460_stored_12467, __G_T_12460_stored_12470, __G_T_12460_stored_12515, __G_T_12460_stored_12518, __G_T_12460_stored_12545, __G_T_12460_stored_12548, __frontier_12456_alt_12490, __frontier_12456_to_sparse_12524, __frontier_12456_use_dense_12510, _G_T_12460, _G_stored_12464, _G_stored_12465, _G_stored_12501, _G_stored_12502, _G_stored_12531, _G_stored_12532, _frontier_12456, _frontier_alt_12474, G, frontier, level, level_idx, unvisited, ) = kernel_28f3591f50dd435ca92a0f364559a38c(___frontier_12456_alt_12490_stored_12520, ___frontier_12456_alt_12490_stored_12521, ___frontier_12456_alt_12490_size_12522, ___frontier_12456_alt_12490_size_12523, __G_T_12460_stored_12467, __G_T_12460_stored_12470, __G_T_12460_stored_12515, __G_T_12460_stored_12518, __G_T_12460_stored_12545, __G_T_12460_stored_12548, __frontier_12456_alt_12490, _G_T_12460, _G_stored_12464, _G_stored_12465, _G_stored_12501, _G_stored_12502, _G_stored_12531, _G_stored_12532, _frontier_12456, _frontier_alt_12474, G, frontier, level, level_idx, unvisited, __frontier_12456_use_dense_12510, __frontier_12456_to_sparse_12524)
                    ___frontier_12456_alt_12490_size_12522 = glam_release!(___frontier_12456_alt_12490_size_12522, glam_args)
                    ___frontier_12456_alt_12490_size_12523 = glam_release!(___frontier_12456_alt_12490_size_12523, glam_args)
                    ___frontier_12456_alt_12490_stored_12520 = glam_release!(___frontier_12456_alt_12490_stored_12520, glam_args)
                    ___frontier_12456_alt_12490_stored_12521 = glam_release!(___frontier_12456_alt_12490_stored_12521, glam_args)
                    if __frontier_12456_to_sparse_12524[]
                        __frontier_12456_to_sparse_12524 = glam_release!(__frontier_12456_to_sparse_12524, glam_args)
                        _frontier_12456 = glam_release!(_frontier_12456, glam_args)
                        _frontier_12456 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_12456_alt_12490, 0), finch_size(__frontier_12456_alt_12490, 1), ))
                        (__G_T_12460_stored_12467, __G_T_12460_stored_12470, __G_T_12460_stored_12515, __G_T_12460_stored_12518, __G_T_12460_stored_12545, __G_T_12460_stored_12548, __frontier_12456_alt_12490, __frontier_12456_use_dense_12510, _G_T_12460, _G_stored_12464, _G_stored_12465, _G_stored_12501, _G_stored_12502, _G_stored_12531, _G_stored_12532, _frontier_12456, _frontier_alt_12474, G, frontier, level, level_idx, unvisited, ) = kernel_86a7eab6587e4c5899cce1d62f9f7add(__frontier_12456_alt_12490, __G_T_12460_stored_12467, __G_T_12460_stored_12470, __G_T_12460_stored_12515, __G_T_12460_stored_12518, __G_T_12460_stored_12545, __G_T_12460_stored_12548, __frontier_12456_use_dense_12510, _G_T_12460, _G_stored_12464, _G_stored_12465, _G_stored_12501, _G_stored_12502, _G_stored_12531, _G_stored_12532, _frontier_alt_12474, G, frontier, level, level_idx, unvisited, _frontier_12456, finch_size(__frontier_12456_alt_12490, 0), finch_size(__frontier_12456_alt_12490, 1))
                    else
                        __frontier_12456_to_sparse_12524 = glam_release!(__frontier_12456_to_sparse_12524, glam_args)
                    end
                else
                    _frontier_12456 = glam_release!(_frontier_12456, glam_args)
                    _frontier_12456 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_alt_12474, 0), finch_size(_G_T_12460, 0), ))
                    _short_circuit_13444 = Finch.ShortCircuitScalar{false, Bool}()
                    (__G_T_12460_stored_12467, __G_T_12460_stored_12470, __G_T_12460_stored_12515, __G_T_12460_stored_12518, __G_T_12460_stored_12545, __G_T_12460_stored_12548, __frontier_12456_alt_12490, __frontier_12456_use_dense_12510, _G_T_12460, _G_stored_12464, _G_stored_12465, _G_stored_12501, _G_stored_12502, _G_stored_12531, _G_stored_12532, _frontier_12456, _frontier_alt_12474, G, frontier, level, level_idx, unvisited, ) = kernel_f848ee8d83e9441fab2a3ae9011e51f6(_frontier_alt_12474, _G_T_12460, unvisited, __G_T_12460_stored_12467, __G_T_12460_stored_12470, __G_T_12460_stored_12515, __G_T_12460_stored_12518, __G_T_12460_stored_12545, __G_T_12460_stored_12548, __frontier_12456_alt_12490, __frontier_12456_use_dense_12510, _G_stored_12464, _G_stored_12465, _G_stored_12501, _G_stored_12502, _G_stored_12531, _G_stored_12532, G, frontier, level, level_idx, _frontier_12456, _short_circuit_13444, finch_size(_frontier_alt_12474, 0), finch_size(_frontier_alt_12474, 1), finch_size(_G_T_12460, 0))
                    _short_circuit_13444 = glam_release!(_short_circuit_13444, glam_args)
                end
                __frontier_12456_in_dense_12493 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_12460_stored_12467, __G_T_12460_stored_12470, __G_T_12460_stored_12515, __G_T_12460_stored_12518, __G_T_12460_stored_12545, __G_T_12460_stored_12548, __frontier_12456_alt_12490, __frontier_12456_in_dense_12493, _G_T_12460, _G_stored_12464, _G_stored_12465, _G_stored_12501, _G_stored_12502, _G_stored_12531, _G_stored_12532, _frontier_12456, _frontier_alt_12474, G, frontier, level, level_idx, unvisited, ) = kernel_28a2178123b247bbbad55cc5b6878585(__frontier_12456_use_dense_12510, __G_T_12460_stored_12467, __G_T_12460_stored_12470, __G_T_12460_stored_12515, __G_T_12460_stored_12518, __G_T_12460_stored_12545, __G_T_12460_stored_12548, __frontier_12456_alt_12490, _G_T_12460, _G_stored_12464, _G_stored_12465, _G_stored_12501, _G_stored_12502, _G_stored_12531, _G_stored_12532, _frontier_12456, _frontier_alt_12474, G, frontier, level, level_idx, unvisited, __frontier_12456_in_dense_12493)
                __frontier_12456_use_dense_12510 = glam_release!(__frontier_12456_use_dense_12510, glam_args)
            end
        else
            _frontier_in_dense_12477 = glam_release!(_frontier_in_dense_12477, glam_args)
            _unvisited_nnz_delta_12753 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            _level_idx_local_12822 = Finch.Scalar{0, Int64}(0)
            __unvisited_nnz_delta_12753_local_12825 = Finch.Scalar{0, Int64}(0)
            (__G_T_12460_stored_12467, __G_T_12460_stored_12470, __G_T_12460_stored_12515, __G_T_12460_stored_12518, __G_T_12460_stored_12545, __G_T_12460_stored_12548, __frontier_12456_alt_12490, _G_T_12460, _G_stored_12464, _G_stored_12465, _G_stored_12501, _G_stored_12502, _G_stored_12531, _G_stored_12532, _frontier_12456, _frontier_alt_12474, G, frontier, level, level_idx, unvisited, _unvisited_nnz_count_12468, ) = kernel_2facf4e37cb34d0ba3f6a27aa92dce88(level, frontier, level_idx, unvisited, __G_T_12460_stored_12467, __G_T_12460_stored_12470, __G_T_12460_stored_12515, __G_T_12460_stored_12518, __G_T_12460_stored_12545, __G_T_12460_stored_12548, __frontier_12456_alt_12490, _G_T_12460, _G_stored_12464, _G_stored_12465, _G_stored_12501, _G_stored_12502, _G_stored_12531, _G_stored_12532, _frontier_12456, _frontier_alt_12474, G, _unvisited_nnz_count_12468, _unvisited_nnz_delta_12753, _level_idx_local_12822, __unvisited_nnz_delta_12753_local_12825, finch_size(level, 0), finch_size(level, 1))
            __unvisited_nnz_delta_12753_local_12825 = glam_release!(__unvisited_nnz_delta_12753_local_12825, glam_args)
            _level_idx_local_12822 = glam_release!(_level_idx_local_12822, glam_args)
            _unvisited_nnz_delta_12753 = glam_release!(_unvisited_nnz_delta_12753, glam_args)
            _frontier_stored_12461 = glam_dimension_size(frontier, 0)
            _unvisited_stored_12462 = glam_nnz(unvisited, _unvisited_nnz_count_12468, 0)
            _frontier_stored_12463 = glam_dimension_size(frontier, 1)
            _unvisited_size_12466 = glam_size(unvisited, 1)
            _unvisited_stored_12469 = glam_nnz(unvisited, _unvisited_nnz_count_12468, 1)
            _push_pull_cost_12471 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _push_pull_cost_12472 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _push_pull_condition_12473 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_12460_stored_12467, __G_T_12460_stored_12470, __G_T_12460_stored_12515, __G_T_12460_stored_12518, __G_T_12460_stored_12545, __G_T_12460_stored_12548, __frontier_12456_alt_12490, _G_T_12460, _G_stored_12464, _G_stored_12465, _G_stored_12501, _G_stored_12502, _G_stored_12531, _G_stored_12532, _frontier_12456, _frontier_alt_12474, _push_pull_condition_12473, G, frontier, level, level_idx, unvisited, ) = kernel_18f7b2b931aa4f3b8526afb9c0c05e0e(_frontier_stored_12461, _unvisited_stored_12462, _frontier_stored_12463, _G_stored_12464, _G_stored_12465, _unvisited_size_12466, __G_T_12460_stored_12467, _unvisited_stored_12469, __G_T_12460_stored_12470, __G_T_12460_stored_12515, __G_T_12460_stored_12518, __G_T_12460_stored_12545, __G_T_12460_stored_12548, __frontier_12456_alt_12490, _G_T_12460, _G_stored_12501, _G_stored_12502, _G_stored_12531, _G_stored_12532, _frontier_12456, _frontier_alt_12474, G, frontier, level, level_idx, unvisited, _push_pull_cost_12471, _push_pull_cost_12472, _push_pull_condition_12473)
            _frontier_stored_12461 = glam_release!(_frontier_stored_12461, glam_args)
            _frontier_stored_12463 = glam_release!(_frontier_stored_12463, glam_args)
            _push_pull_cost_12471 = glam_release!(_push_pull_cost_12471, glam_args)
            _push_pull_cost_12472 = glam_release!(_push_pull_cost_12472, glam_args)
            _unvisited_size_12466 = glam_release!(_unvisited_size_12466, glam_args)
            _unvisited_stored_12462 = glam_release!(_unvisited_stored_12462, glam_args)
            _unvisited_stored_12469 = glam_release!(_unvisited_stored_12469, glam_args)
            if _push_pull_condition_12473[]
                _push_pull_condition_12473 = glam_release!(_push_pull_condition_12473, glam_args)
                ___frontier_12456_alt_12490_size_12526 = glam_size(__frontier_12456_alt_12490, 0)
                ___frontier_12456_alt_12490_size_12527 = glam_size(__frontier_12456_alt_12490, 1)
                _frontier_stored_12528 = glam_dimension_size(frontier, 0)
                _unvisited_stored_12529 = glam_nnz(unvisited, _unvisited_nnz_count_12468, 0)
                _frontier_stored_12530 = glam_dimension_size(frontier, 1)
                _unvisited_size_12533 = glam_size(unvisited, 1)
                __frontier_12456_est_12534 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __frontier_12456_use_dense_12525 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_12460_stored_12467, __G_T_12460_stored_12470, __G_T_12460_stored_12515, __G_T_12460_stored_12518, __G_T_12460_stored_12545, __G_T_12460_stored_12548, __frontier_12456_alt_12490, __frontier_12456_use_dense_12525, _G_T_12460, _G_stored_12464, _G_stored_12465, _G_stored_12501, _G_stored_12502, _G_stored_12531, _G_stored_12532, _frontier_12456, _frontier_alt_12474, G, frontier, level, level_idx, unvisited, ) = kernel_646a029032f64e978e58fdfe04e2422d(_frontier_stored_12528, _unvisited_stored_12529, _frontier_stored_12530, _G_stored_12531, _G_stored_12532, _unvisited_size_12533, ___frontier_12456_alt_12490_size_12526, ___frontier_12456_alt_12490_size_12527, __G_T_12460_stored_12467, __G_T_12460_stored_12470, __G_T_12460_stored_12515, __G_T_12460_stored_12518, __G_T_12460_stored_12545, __G_T_12460_stored_12548, __frontier_12456_alt_12490, _G_T_12460, _G_stored_12464, _G_stored_12465, _G_stored_12501, _G_stored_12502, _frontier_12456, _frontier_alt_12474, G, frontier, level, level_idx, unvisited, __frontier_12456_est_12534, __frontier_12456_use_dense_12525)
                ___frontier_12456_alt_12490_size_12526 = glam_release!(___frontier_12456_alt_12490_size_12526, glam_args)
                ___frontier_12456_alt_12490_size_12527 = glam_release!(___frontier_12456_alt_12490_size_12527, glam_args)
                __frontier_12456_est_12534 = glam_release!(__frontier_12456_est_12534, glam_args)
                _frontier_stored_12528 = glam_release!(_frontier_stored_12528, glam_args)
                _frontier_stored_12530 = glam_release!(_frontier_stored_12530, glam_args)
                _unvisited_size_12533 = glam_release!(_unvisited_size_12533, glam_args)
                _unvisited_stored_12529 = glam_release!(_unvisited_stored_12529, glam_args)
                if __frontier_12456_use_dense_12525[]
                    ___frontier_12456_alt_12490_nnz_count_12494 = glam_release!(___frontier_12456_alt_12490_nnz_count_12494, glam_args)
                    __frontier_12456_alt_12490 = glam_release!(__frontier_12456_alt_12490, glam_args)
                    __frontier_12456_alt_12490 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(frontier, 0), finch_size(G, 1), ))
                    ___frontier_12456_alt_12490_nnz_count_12494 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    ____frontier_12456_alt_12490_nnz_count_12494_local_13917 = Finch.Scalar{0, Int64}(0)
                    (__G_T_12460_stored_12467, __G_T_12460_stored_12470, __G_T_12460_stored_12515, __G_T_12460_stored_12518, __G_T_12460_stored_12545, __G_T_12460_stored_12548, __frontier_12456_alt_12490, _G_T_12460, _G_stored_12464, _G_stored_12465, _G_stored_12501, _G_stored_12502, _G_stored_12531, _G_stored_12532, _frontier_12456, _frontier_alt_12474, G, frontier, level, level_idx, unvisited, ___frontier_12456_alt_12490_nnz_count_12494, ) = kernel_cbf763abf7bf444b90925cf01d89295d(frontier, G, unvisited, __G_T_12460_stored_12467, __G_T_12460_stored_12470, __G_T_12460_stored_12515, __G_T_12460_stored_12518, __G_T_12460_stored_12545, __G_T_12460_stored_12548, _G_T_12460, _G_stored_12464, _G_stored_12465, _G_stored_12501, _G_stored_12502, _G_stored_12531, _G_stored_12532, _frontier_12456, _frontier_alt_12474, level, level_idx, __frontier_12456_alt_12490, ___frontier_12456_alt_12490_nnz_count_12494, ____frontier_12456_alt_12490_nnz_count_12494_local_13917, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                    ____frontier_12456_alt_12490_nnz_count_12494_local_13917 = glam_release!(____frontier_12456_alt_12490_nnz_count_12494_local_13917, glam_args)
                    __frontier_12456_use_dense_12525 = glam_release!(__frontier_12456_use_dense_12525, glam_args)
                    ___frontier_12456_alt_12490_stored_12535 = glam_nnz(__frontier_12456_alt_12490, ___frontier_12456_alt_12490_nnz_count_12494, 0)
                    ___frontier_12456_alt_12490_stored_12536 = glam_nnz(__frontier_12456_alt_12490, ___frontier_12456_alt_12490_nnz_count_12494, 1)
                    ___frontier_12456_alt_12490_size_12537 = glam_size(__frontier_12456_alt_12490, 0)
                    ___frontier_12456_alt_12490_size_12538 = glam_size(__frontier_12456_alt_12490, 1)
                    __frontier_12456_use_dense_12525 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_12456_to_sparse_12539 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_12460_stored_12467, __G_T_12460_stored_12470, __G_T_12460_stored_12515, __G_T_12460_stored_12518, __G_T_12460_stored_12545, __G_T_12460_stored_12548, __frontier_12456_alt_12490, __frontier_12456_to_sparse_12539, __frontier_12456_use_dense_12525, _G_T_12460, _G_stored_12464, _G_stored_12465, _G_stored_12501, _G_stored_12502, _G_stored_12531, _G_stored_12532, _frontier_12456, _frontier_alt_12474, G, frontier, level, level_idx, unvisited, ) = kernel_28f3591f50dd435ca92a0f364559a38c(___frontier_12456_alt_12490_stored_12535, ___frontier_12456_alt_12490_stored_12536, ___frontier_12456_alt_12490_size_12537, ___frontier_12456_alt_12490_size_12538, __G_T_12460_stored_12467, __G_T_12460_stored_12470, __G_T_12460_stored_12515, __G_T_12460_stored_12518, __G_T_12460_stored_12545, __G_T_12460_stored_12548, __frontier_12456_alt_12490, _G_T_12460, _G_stored_12464, _G_stored_12465, _G_stored_12501, _G_stored_12502, _G_stored_12531, _G_stored_12532, _frontier_12456, _frontier_alt_12474, G, frontier, level, level_idx, unvisited, __frontier_12456_use_dense_12525, __frontier_12456_to_sparse_12539)
                    ___frontier_12456_alt_12490_size_12537 = glam_release!(___frontier_12456_alt_12490_size_12537, glam_args)
                    ___frontier_12456_alt_12490_size_12538 = glam_release!(___frontier_12456_alt_12490_size_12538, glam_args)
                    ___frontier_12456_alt_12490_stored_12535 = glam_release!(___frontier_12456_alt_12490_stored_12535, glam_args)
                    ___frontier_12456_alt_12490_stored_12536 = glam_release!(___frontier_12456_alt_12490_stored_12536, glam_args)
                    if __frontier_12456_to_sparse_12539[]
                        __frontier_12456_to_sparse_12539 = glam_release!(__frontier_12456_to_sparse_12539, glam_args)
                        _frontier_12456 = glam_release!(_frontier_12456, glam_args)
                        _frontier_12456 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_12456_alt_12490, 0), finch_size(__frontier_12456_alt_12490, 1), ))
                        (__G_T_12460_stored_12467, __G_T_12460_stored_12470, __G_T_12460_stored_12515, __G_T_12460_stored_12518, __G_T_12460_stored_12545, __G_T_12460_stored_12548, __frontier_12456_alt_12490, __frontier_12456_use_dense_12525, _G_T_12460, _G_stored_12464, _G_stored_12465, _G_stored_12501, _G_stored_12502, _G_stored_12531, _G_stored_12532, _frontier_12456, _frontier_alt_12474, G, frontier, level, level_idx, unvisited, ) = kernel_86a7eab6587e4c5899cce1d62f9f7add(__frontier_12456_alt_12490, __G_T_12460_stored_12467, __G_T_12460_stored_12470, __G_T_12460_stored_12515, __G_T_12460_stored_12518, __G_T_12460_stored_12545, __G_T_12460_stored_12548, __frontier_12456_use_dense_12525, _G_T_12460, _G_stored_12464, _G_stored_12465, _G_stored_12501, _G_stored_12502, _G_stored_12531, _G_stored_12532, _frontier_alt_12474, G, frontier, level, level_idx, unvisited, _frontier_12456, finch_size(__frontier_12456_alt_12490, 0), finch_size(__frontier_12456_alt_12490, 1))
                    else
                        __frontier_12456_to_sparse_12539 = glam_release!(__frontier_12456_to_sparse_12539, glam_args)
                    end
                else
                    _frontier_12456 = glam_release!(_frontier_12456, glam_args)
                    _frontier_12456 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(frontier, 0), finch_size(G, 1), ))
                    (__G_T_12460_stored_12467, __G_T_12460_stored_12470, __G_T_12460_stored_12515, __G_T_12460_stored_12518, __G_T_12460_stored_12545, __G_T_12460_stored_12548, __frontier_12456_alt_12490, __frontier_12456_use_dense_12525, _G_T_12460, _G_stored_12464, _G_stored_12465, _G_stored_12501, _G_stored_12502, _G_stored_12531, _G_stored_12532, _frontier_12456, _frontier_alt_12474, G, frontier, level, level_idx, unvisited, ) = kernel_a75ccc028d6543249c2c329d130c8a81(frontier, G, unvisited, __G_T_12460_stored_12467, __G_T_12460_stored_12470, __G_T_12460_stored_12515, __G_T_12460_stored_12518, __G_T_12460_stored_12545, __G_T_12460_stored_12548, __frontier_12456_alt_12490, __frontier_12456_use_dense_12525, _G_T_12460, _G_stored_12464, _G_stored_12465, _G_stored_12501, _G_stored_12502, _G_stored_12531, _G_stored_12532, _frontier_alt_12474, level, level_idx, _frontier_12456, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                end
                __frontier_12456_in_dense_12493 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_12460_stored_12467, __G_T_12460_stored_12470, __G_T_12460_stored_12515, __G_T_12460_stored_12518, __G_T_12460_stored_12545, __G_T_12460_stored_12548, __frontier_12456_alt_12490, __frontier_12456_in_dense_12493, _G_T_12460, _G_stored_12464, _G_stored_12465, _G_stored_12501, _G_stored_12502, _G_stored_12531, _G_stored_12532, _frontier_12456, _frontier_alt_12474, G, frontier, level, level_idx, unvisited, ) = kernel_28a2178123b247bbbad55cc5b6878585(__frontier_12456_use_dense_12525, __G_T_12460_stored_12467, __G_T_12460_stored_12470, __G_T_12460_stored_12515, __G_T_12460_stored_12518, __G_T_12460_stored_12545, __G_T_12460_stored_12548, __frontier_12456_alt_12490, _G_T_12460, _G_stored_12464, _G_stored_12465, _G_stored_12501, _G_stored_12502, _G_stored_12531, _G_stored_12532, _frontier_12456, _frontier_alt_12474, G, frontier, level, level_idx, unvisited, __frontier_12456_in_dense_12493)
                __frontier_12456_use_dense_12525 = glam_release!(__frontier_12456_use_dense_12525, glam_args)
            else
                _push_pull_condition_12473 = glam_release!(_push_pull_condition_12473, glam_args)
                ___frontier_12456_alt_12490_size_12541 = glam_size(__frontier_12456_alt_12490, 0)
                ___frontier_12456_alt_12490_size_12542 = glam_size(__frontier_12456_alt_12490, 1)
                _frontier_stored_12543 = glam_dimension_size(frontier, 0)
                _unvisited_stored_12544 = glam_nnz(unvisited, _unvisited_nnz_count_12468, 0)
                _unvisited_stored_12546 = glam_nnz(unvisited, _unvisited_nnz_count_12468, 1)
                _frontier_stored_12547 = glam_dimension_size(frontier, 1)
                __frontier_12456_est_12549 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __frontier_12456_use_dense_12540 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_12460_stored_12467, __G_T_12460_stored_12470, __G_T_12460_stored_12515, __G_T_12460_stored_12518, __G_T_12460_stored_12545, __G_T_12460_stored_12548, __frontier_12456_alt_12490, __frontier_12456_use_dense_12540, _G_T_12460, _G_stored_12464, _G_stored_12465, _G_stored_12501, _G_stored_12502, _G_stored_12531, _G_stored_12532, _frontier_12456, _frontier_alt_12474, G, frontier, level, level_idx, unvisited, ) = kernel_5af41eb20d6c4e719a75bd84f2d9e4b1(_frontier_stored_12543, _unvisited_stored_12544, __G_T_12460_stored_12545, _unvisited_stored_12546, _frontier_stored_12547, __G_T_12460_stored_12548, ___frontier_12456_alt_12490_size_12541, ___frontier_12456_alt_12490_size_12542, __G_T_12460_stored_12467, __G_T_12460_stored_12470, __G_T_12460_stored_12515, __G_T_12460_stored_12518, __frontier_12456_alt_12490, _G_T_12460, _G_stored_12464, _G_stored_12465, _G_stored_12501, _G_stored_12502, _G_stored_12531, _G_stored_12532, _frontier_12456, _frontier_alt_12474, G, frontier, level, level_idx, unvisited, __frontier_12456_est_12549, __frontier_12456_use_dense_12540)
                ___frontier_12456_alt_12490_size_12541 = glam_release!(___frontier_12456_alt_12490_size_12541, glam_args)
                ___frontier_12456_alt_12490_size_12542 = glam_release!(___frontier_12456_alt_12490_size_12542, glam_args)
                __frontier_12456_est_12549 = glam_release!(__frontier_12456_est_12549, glam_args)
                _frontier_stored_12543 = glam_release!(_frontier_stored_12543, glam_args)
                _frontier_stored_12547 = glam_release!(_frontier_stored_12547, glam_args)
                _unvisited_stored_12544 = glam_release!(_unvisited_stored_12544, glam_args)
                _unvisited_stored_12546 = glam_release!(_unvisited_stored_12546, glam_args)
                if __frontier_12456_use_dense_12540[]
                    ___frontier_12456_alt_12490_nnz_count_12494 = glam_release!(___frontier_12456_alt_12490_nnz_count_12494, glam_args)
                    __frontier_12456_alt_12490 = glam_release!(__frontier_12456_alt_12490, glam_args)
                    __frontier_12456_alt_12490 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(frontier, 0), finch_size(_G_T_12460, 0), ))
                    ___frontier_12456_alt_12490_nnz_count_12494 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    _short_circuit_14251 = Finch.ShortCircuitScalar{false, Bool}()
                    ____frontier_12456_alt_12490_nnz_count_12494_local_14317 = Finch.Scalar{0, Int64}(0)
                    (__G_T_12460_stored_12467, __G_T_12460_stored_12470, __G_T_12460_stored_12515, __G_T_12460_stored_12518, __G_T_12460_stored_12545, __G_T_12460_stored_12548, __frontier_12456_alt_12490, _G_T_12460, _G_stored_12464, _G_stored_12465, _G_stored_12501, _G_stored_12502, _G_stored_12531, _G_stored_12532, _frontier_12456, _frontier_alt_12474, G, frontier, level, level_idx, unvisited, ___frontier_12456_alt_12490_nnz_count_12494, ) = kernel_1081e80ce0a44e559d69a26e9fdf7c16(frontier, _G_T_12460, unvisited, __G_T_12460_stored_12467, __G_T_12460_stored_12470, __G_T_12460_stored_12515, __G_T_12460_stored_12518, __G_T_12460_stored_12545, __G_T_12460_stored_12548, _G_stored_12464, _G_stored_12465, _G_stored_12501, _G_stored_12502, _G_stored_12531, _G_stored_12532, _frontier_12456, _frontier_alt_12474, G, level, level_idx, __frontier_12456_alt_12490, ___frontier_12456_alt_12490_nnz_count_12494, _short_circuit_14251, ____frontier_12456_alt_12490_nnz_count_12494_local_14317, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(_G_T_12460, 0))
                    ____frontier_12456_alt_12490_nnz_count_12494_local_14317 = glam_release!(____frontier_12456_alt_12490_nnz_count_12494_local_14317, glam_args)
                    __frontier_12456_use_dense_12540 = glam_release!(__frontier_12456_use_dense_12540, glam_args)
                    _short_circuit_14251 = glam_release!(_short_circuit_14251, glam_args)
                    ___frontier_12456_alt_12490_stored_12550 = glam_nnz(__frontier_12456_alt_12490, ___frontier_12456_alt_12490_nnz_count_12494, 0)
                    ___frontier_12456_alt_12490_stored_12551 = glam_nnz(__frontier_12456_alt_12490, ___frontier_12456_alt_12490_nnz_count_12494, 1)
                    ___frontier_12456_alt_12490_size_12552 = glam_size(__frontier_12456_alt_12490, 0)
                    ___frontier_12456_alt_12490_size_12553 = glam_size(__frontier_12456_alt_12490, 1)
                    __frontier_12456_use_dense_12540 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_12456_to_sparse_12554 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_12460_stored_12467, __G_T_12460_stored_12470, __G_T_12460_stored_12515, __G_T_12460_stored_12518, __G_T_12460_stored_12545, __G_T_12460_stored_12548, __frontier_12456_alt_12490, __frontier_12456_to_sparse_12554, __frontier_12456_use_dense_12540, _G_T_12460, _G_stored_12464, _G_stored_12465, _G_stored_12501, _G_stored_12502, _G_stored_12531, _G_stored_12532, _frontier_12456, _frontier_alt_12474, G, frontier, level, level_idx, unvisited, ) = kernel_28f3591f50dd435ca92a0f364559a38c(___frontier_12456_alt_12490_stored_12550, ___frontier_12456_alt_12490_stored_12551, ___frontier_12456_alt_12490_size_12552, ___frontier_12456_alt_12490_size_12553, __G_T_12460_stored_12467, __G_T_12460_stored_12470, __G_T_12460_stored_12515, __G_T_12460_stored_12518, __G_T_12460_stored_12545, __G_T_12460_stored_12548, __frontier_12456_alt_12490, _G_T_12460, _G_stored_12464, _G_stored_12465, _G_stored_12501, _G_stored_12502, _G_stored_12531, _G_stored_12532, _frontier_12456, _frontier_alt_12474, G, frontier, level, level_idx, unvisited, __frontier_12456_use_dense_12540, __frontier_12456_to_sparse_12554)
                    ___frontier_12456_alt_12490_size_12552 = glam_release!(___frontier_12456_alt_12490_size_12552, glam_args)
                    ___frontier_12456_alt_12490_size_12553 = glam_release!(___frontier_12456_alt_12490_size_12553, glam_args)
                    ___frontier_12456_alt_12490_stored_12550 = glam_release!(___frontier_12456_alt_12490_stored_12550, glam_args)
                    ___frontier_12456_alt_12490_stored_12551 = glam_release!(___frontier_12456_alt_12490_stored_12551, glam_args)
                    if __frontier_12456_to_sparse_12554[]
                        __frontier_12456_to_sparse_12554 = glam_release!(__frontier_12456_to_sparse_12554, glam_args)
                        _frontier_12456 = glam_release!(_frontier_12456, glam_args)
                        _frontier_12456 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_12456_alt_12490, 0), finch_size(__frontier_12456_alt_12490, 1), ))
                        (__G_T_12460_stored_12467, __G_T_12460_stored_12470, __G_T_12460_stored_12515, __G_T_12460_stored_12518, __G_T_12460_stored_12545, __G_T_12460_stored_12548, __frontier_12456_alt_12490, __frontier_12456_use_dense_12540, _G_T_12460, _G_stored_12464, _G_stored_12465, _G_stored_12501, _G_stored_12502, _G_stored_12531, _G_stored_12532, _frontier_12456, _frontier_alt_12474, G, frontier, level, level_idx, unvisited, ) = kernel_86a7eab6587e4c5899cce1d62f9f7add(__frontier_12456_alt_12490, __G_T_12460_stored_12467, __G_T_12460_stored_12470, __G_T_12460_stored_12515, __G_T_12460_stored_12518, __G_T_12460_stored_12545, __G_T_12460_stored_12548, __frontier_12456_use_dense_12540, _G_T_12460, _G_stored_12464, _G_stored_12465, _G_stored_12501, _G_stored_12502, _G_stored_12531, _G_stored_12532, _frontier_alt_12474, G, frontier, level, level_idx, unvisited, _frontier_12456, finch_size(__frontier_12456_alt_12490, 0), finch_size(__frontier_12456_alt_12490, 1))
                    else
                        __frontier_12456_to_sparse_12554 = glam_release!(__frontier_12456_to_sparse_12554, glam_args)
                    end
                else
                    _frontier_12456 = glam_release!(_frontier_12456, glam_args)
                    _frontier_12456 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(frontier, 0), finch_size(_G_T_12460, 0), ))
                    _short_circuit_14320 = Finch.ShortCircuitScalar{false, Bool}()
                    (__G_T_12460_stored_12467, __G_T_12460_stored_12470, __G_T_12460_stored_12515, __G_T_12460_stored_12518, __G_T_12460_stored_12545, __G_T_12460_stored_12548, __frontier_12456_alt_12490, __frontier_12456_use_dense_12540, _G_T_12460, _G_stored_12464, _G_stored_12465, _G_stored_12501, _G_stored_12502, _G_stored_12531, _G_stored_12532, _frontier_12456, _frontier_alt_12474, G, frontier, level, level_idx, unvisited, ) = kernel_c00c6f5860494801957240ca7e9f237e(frontier, _G_T_12460, unvisited, __G_T_12460_stored_12467, __G_T_12460_stored_12470, __G_T_12460_stored_12515, __G_T_12460_stored_12518, __G_T_12460_stored_12545, __G_T_12460_stored_12548, __frontier_12456_alt_12490, __frontier_12456_use_dense_12540, _G_stored_12464, _G_stored_12465, _G_stored_12501, _G_stored_12502, _G_stored_12531, _G_stored_12532, _frontier_alt_12474, G, level, level_idx, _frontier_12456, _short_circuit_14320, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(_G_T_12460, 0))
                    _short_circuit_14320 = glam_release!(_short_circuit_14320, glam_args)
                end
                __frontier_12456_in_dense_12493 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_12460_stored_12467, __G_T_12460_stored_12470, __G_T_12460_stored_12515, __G_T_12460_stored_12518, __G_T_12460_stored_12545, __G_T_12460_stored_12548, __frontier_12456_alt_12490, __frontier_12456_in_dense_12493, _G_T_12460, _G_stored_12464, _G_stored_12465, _G_stored_12501, _G_stored_12502, _G_stored_12531, _G_stored_12532, _frontier_12456, _frontier_alt_12474, G, frontier, level, level_idx, unvisited, ) = kernel_28a2178123b247bbbad55cc5b6878585(__frontier_12456_use_dense_12540, __G_T_12460_stored_12467, __G_T_12460_stored_12470, __G_T_12460_stored_12515, __G_T_12460_stored_12518, __G_T_12460_stored_12545, __G_T_12460_stored_12548, __frontier_12456_alt_12490, _G_T_12460, _G_stored_12464, _G_stored_12465, _G_stored_12501, _G_stored_12502, _G_stored_12531, _G_stored_12532, _frontier_12456, _frontier_alt_12474, G, frontier, level, level_idx, unvisited, __frontier_12456_in_dense_12493)
                __frontier_12456_use_dense_12540 = glam_release!(__frontier_12456_use_dense_12540, glam_args)
            end
        end
        __frontier_alt_12474_size_12480 = glam_size(_frontier_alt_12474, 0)
        __frontier_alt_12474_size_12481 = glam_size(_frontier_alt_12474, 1)
        if __frontier_12456_in_dense_12493[]
            __frontier_12456_stored_12482 = glam_nnz(__frontier_12456_alt_12490, ___frontier_12456_alt_12490_nnz_count_12494, 0)
            __frontier_12456_stored_12483 = glam_nnz(__frontier_12456_alt_12490, ___frontier_12456_alt_12490_nnz_count_12494, 1)
            _frontier_est_12484 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _frontier_use_dense_12479 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_12460_stored_12467, __G_T_12460_stored_12470, __G_T_12460_stored_12515, __G_T_12460_stored_12518, __G_T_12460_stored_12545, __G_T_12460_stored_12548, __frontier_12456_alt_12490, __frontier_12456_in_dense_12493, _G_T_12460, _G_stored_12464, _G_stored_12465, _G_stored_12501, _G_stored_12502, _G_stored_12531, _G_stored_12532, _frontier_12456, _frontier_alt_12474, _frontier_use_dense_12479, G, frontier, level, level_idx, unvisited, ) = kernel_4817a207275d4f58ad1eb0cb151e7044(__frontier_12456_stored_12482, __frontier_12456_stored_12483, __frontier_alt_12474_size_12480, __frontier_alt_12474_size_12481, __G_T_12460_stored_12467, __G_T_12460_stored_12470, __G_T_12460_stored_12515, __G_T_12460_stored_12518, __G_T_12460_stored_12545, __G_T_12460_stored_12548, __frontier_12456_alt_12490, __frontier_12456_in_dense_12493, _G_T_12460, _G_stored_12464, _G_stored_12465, _G_stored_12501, _G_stored_12502, _G_stored_12531, _G_stored_12532, _frontier_12456, _frontier_alt_12474, G, frontier, level, level_idx, unvisited, _frontier_est_12484, _frontier_use_dense_12479)
            __frontier_12456_stored_12482 = glam_release!(__frontier_12456_stored_12482, glam_args)
            __frontier_12456_stored_12483 = glam_release!(__frontier_12456_stored_12483, glam_args)
            __frontier_alt_12474_size_12480 = glam_release!(__frontier_alt_12474_size_12480, glam_args)
            __frontier_alt_12474_size_12481 = glam_release!(__frontier_alt_12474_size_12481, glam_args)
            _frontier_est_12484 = glam_release!(_frontier_est_12484, glam_args)
            if _frontier_use_dense_12479[]
                __frontier_alt_12474_nnz_count_12478 = glam_release!(__frontier_alt_12474_nnz_count_12478, glam_args)
                _frontier_alt_12474 = glam_release!(_frontier_alt_12474, glam_args)
                _frontier_alt_12474 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(__frontier_12456_alt_12490, 0), finch_size(__frontier_12456_alt_12490, 1), ))
                __frontier_alt_12474_nnz_count_12478 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___frontier_alt_12474_nnz_count_12478_local_14780 = Finch.Scalar{0, Int64}(0)
                (__G_T_12460_stored_12467, __G_T_12460_stored_12470, __G_T_12460_stored_12515, __G_T_12460_stored_12518, __G_T_12460_stored_12545, __G_T_12460_stored_12548, __frontier_12456_alt_12490, __frontier_12456_in_dense_12493, _G_T_12460, _G_stored_12464, _G_stored_12465, _G_stored_12501, _G_stored_12502, _G_stored_12531, _G_stored_12532, _frontier_12456, _frontier_alt_12474, G, frontier, level, level_idx, unvisited, __frontier_alt_12474_nnz_count_12478, ) = kernel_2a70f78a7f4a4b86b13c514f33fdad32(__frontier_12456_alt_12490, __G_T_12460_stored_12467, __G_T_12460_stored_12470, __G_T_12460_stored_12515, __G_T_12460_stored_12518, __G_T_12460_stored_12545, __G_T_12460_stored_12548, __frontier_12456_in_dense_12493, _G_T_12460, _G_stored_12464, _G_stored_12465, _G_stored_12501, _G_stored_12502, _G_stored_12531, _G_stored_12532, _frontier_12456, G, frontier, level, level_idx, unvisited, _frontier_alt_12474, __frontier_alt_12474_nnz_count_12478, ___frontier_alt_12474_nnz_count_12478_local_14780, finch_size(__frontier_12456_alt_12490, 0), finch_size(__frontier_12456_alt_12490, 1))
                ___frontier_alt_12474_nnz_count_12478_local_14780 = glam_release!(___frontier_alt_12474_nnz_count_12478_local_14780, glam_args)
                _frontier_use_dense_12479 = glam_release!(_frontier_use_dense_12479, glam_args)
                __frontier_alt_12474_stored_12485 = glam_nnz(_frontier_alt_12474, __frontier_alt_12474_nnz_count_12478, 0)
                __frontier_alt_12474_stored_12486 = glam_nnz(_frontier_alt_12474, __frontier_alt_12474_nnz_count_12478, 1)
                __frontier_alt_12474_size_12487 = glam_size(_frontier_alt_12474, 0)
                __frontier_alt_12474_size_12488 = glam_size(_frontier_alt_12474, 1)
                _frontier_use_dense_12479 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _frontier_to_sparse_12489 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_12460_stored_12467, __G_T_12460_stored_12470, __G_T_12460_stored_12515, __G_T_12460_stored_12518, __G_T_12460_stored_12545, __G_T_12460_stored_12548, __frontier_12456_alt_12490, __frontier_12456_in_dense_12493, _G_T_12460, _G_stored_12464, _G_stored_12465, _G_stored_12501, _G_stored_12502, _G_stored_12531, _G_stored_12532, _frontier_12456, _frontier_alt_12474, _frontier_to_sparse_12489, _frontier_use_dense_12479, G, frontier, level, level_idx, unvisited, ) = kernel_39ae48785631436ca7019b7f88256997(__frontier_alt_12474_stored_12485, __frontier_alt_12474_stored_12486, __frontier_alt_12474_size_12487, __frontier_alt_12474_size_12488, __G_T_12460_stored_12467, __G_T_12460_stored_12470, __G_T_12460_stored_12515, __G_T_12460_stored_12518, __G_T_12460_stored_12545, __G_T_12460_stored_12548, __frontier_12456_alt_12490, __frontier_12456_in_dense_12493, _G_T_12460, _G_stored_12464, _G_stored_12465, _G_stored_12501, _G_stored_12502, _G_stored_12531, _G_stored_12532, _frontier_12456, _frontier_alt_12474, G, frontier, level, level_idx, unvisited, _frontier_use_dense_12479, _frontier_to_sparse_12489)
                __frontier_alt_12474_size_12487 = glam_release!(__frontier_alt_12474_size_12487, glam_args)
                __frontier_alt_12474_size_12488 = glam_release!(__frontier_alt_12474_size_12488, glam_args)
                __frontier_alt_12474_stored_12485 = glam_release!(__frontier_alt_12474_stored_12485, glam_args)
                __frontier_alt_12474_stored_12486 = glam_release!(__frontier_alt_12474_stored_12486, glam_args)
                if _frontier_to_sparse_12489[]
                    _frontier_to_sparse_12489 = glam_release!(_frontier_to_sparse_12489, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_12456_alt_12490, 0), finch_size(__frontier_12456_alt_12490, 1), ))
                    (__G_T_12460_stored_12467, __G_T_12460_stored_12470, __G_T_12460_stored_12515, __G_T_12460_stored_12518, __G_T_12460_stored_12545, __G_T_12460_stored_12548, __frontier_12456_alt_12490, __frontier_12456_in_dense_12493, _G_T_12460, _G_stored_12464, _G_stored_12465, _G_stored_12501, _G_stored_12502, _G_stored_12531, _G_stored_12532, _frontier_12456, _frontier_alt_12474, _frontier_use_dense_12479, G, frontier, level, level_idx, unvisited, ) = kernel_c12c34414d644b58bd4ea7755d65a055(__frontier_12456_alt_12490, __G_T_12460_stored_12467, __G_T_12460_stored_12470, __G_T_12460_stored_12515, __G_T_12460_stored_12518, __G_T_12460_stored_12545, __G_T_12460_stored_12548, __frontier_12456_in_dense_12493, _G_T_12460, _G_stored_12464, _G_stored_12465, _G_stored_12501, _G_stored_12502, _G_stored_12531, _G_stored_12532, _frontier_12456, _frontier_alt_12474, _frontier_use_dense_12479, G, level, level_idx, unvisited, frontier, finch_size(__frontier_12456_alt_12490, 0), finch_size(__frontier_12456_alt_12490, 1))
                else
                    _frontier_to_sparse_12489 = glam_release!(_frontier_to_sparse_12489, glam_args)
                end
            else
                frontier = glam_release!(frontier, glam_args)
                frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_12456_alt_12490, 0), finch_size(__frontier_12456_alt_12490, 1), ))
                (__G_T_12460_stored_12467, __G_T_12460_stored_12470, __G_T_12460_stored_12515, __G_T_12460_stored_12518, __G_T_12460_stored_12545, __G_T_12460_stored_12548, __frontier_12456_alt_12490, __frontier_12456_in_dense_12493, _G_T_12460, _G_stored_12464, _G_stored_12465, _G_stored_12501, _G_stored_12502, _G_stored_12531, _G_stored_12532, _frontier_12456, _frontier_alt_12474, _frontier_use_dense_12479, G, frontier, level, level_idx, unvisited, ) = kernel_c12c34414d644b58bd4ea7755d65a055(__frontier_12456_alt_12490, __G_T_12460_stored_12467, __G_T_12460_stored_12470, __G_T_12460_stored_12515, __G_T_12460_stored_12518, __G_T_12460_stored_12545, __G_T_12460_stored_12548, __frontier_12456_in_dense_12493, _G_T_12460, _G_stored_12464, _G_stored_12465, _G_stored_12501, _G_stored_12502, _G_stored_12531, _G_stored_12532, _frontier_12456, _frontier_alt_12474, _frontier_use_dense_12479, G, level, level_idx, unvisited, frontier, finch_size(__frontier_12456_alt_12490, 0), finch_size(__frontier_12456_alt_12490, 1))
            end
        else
            __frontier_12456_stored_12482 = glam_dimension_size(_frontier_12456, 0)
            __frontier_12456_stored_12483 = glam_dimension_size(_frontier_12456, 1)
            _frontier_est_12484 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _frontier_use_dense_12479 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_12460_stored_12467, __G_T_12460_stored_12470, __G_T_12460_stored_12515, __G_T_12460_stored_12518, __G_T_12460_stored_12545, __G_T_12460_stored_12548, __frontier_12456_alt_12490, __frontier_12456_in_dense_12493, _G_T_12460, _G_stored_12464, _G_stored_12465, _G_stored_12501, _G_stored_12502, _G_stored_12531, _G_stored_12532, _frontier_12456, _frontier_alt_12474, _frontier_use_dense_12479, G, frontier, level, level_idx, unvisited, ) = kernel_4817a207275d4f58ad1eb0cb151e7044(__frontier_12456_stored_12482, __frontier_12456_stored_12483, __frontier_alt_12474_size_12480, __frontier_alt_12474_size_12481, __G_T_12460_stored_12467, __G_T_12460_stored_12470, __G_T_12460_stored_12515, __G_T_12460_stored_12518, __G_T_12460_stored_12545, __G_T_12460_stored_12548, __frontier_12456_alt_12490, __frontier_12456_in_dense_12493, _G_T_12460, _G_stored_12464, _G_stored_12465, _G_stored_12501, _G_stored_12502, _G_stored_12531, _G_stored_12532, _frontier_12456, _frontier_alt_12474, G, frontier, level, level_idx, unvisited, _frontier_est_12484, _frontier_use_dense_12479)
            __frontier_12456_stored_12482 = glam_release!(__frontier_12456_stored_12482, glam_args)
            __frontier_12456_stored_12483 = glam_release!(__frontier_12456_stored_12483, glam_args)
            __frontier_alt_12474_size_12480 = glam_release!(__frontier_alt_12474_size_12480, glam_args)
            __frontier_alt_12474_size_12481 = glam_release!(__frontier_alt_12474_size_12481, glam_args)
            _frontier_est_12484 = glam_release!(_frontier_est_12484, glam_args)
            if _frontier_use_dense_12479[]
                __frontier_alt_12474_nnz_count_12478 = glam_release!(__frontier_alt_12474_nnz_count_12478, glam_args)
                _frontier_alt_12474 = glam_release!(_frontier_alt_12474, glam_args)
                _frontier_alt_12474 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_frontier_12456, 0), finch_size(_frontier_12456, 1), ))
                __frontier_alt_12474_nnz_count_12478 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___frontier_alt_12474_nnz_count_12478_local_15119 = Finch.Scalar{0, Int64}(0)
                (__G_T_12460_stored_12467, __G_T_12460_stored_12470, __G_T_12460_stored_12515, __G_T_12460_stored_12518, __G_T_12460_stored_12545, __G_T_12460_stored_12548, __frontier_12456_alt_12490, __frontier_12456_in_dense_12493, _G_T_12460, _G_stored_12464, _G_stored_12465, _G_stored_12501, _G_stored_12502, _G_stored_12531, _G_stored_12532, _frontier_12456, _frontier_alt_12474, G, frontier, level, level_idx, unvisited, __frontier_alt_12474_nnz_count_12478, ) = kernel_8f1ccae7630f452fba274dfa88e18254(_frontier_12456, __G_T_12460_stored_12467, __G_T_12460_stored_12470, __G_T_12460_stored_12515, __G_T_12460_stored_12518, __G_T_12460_stored_12545, __G_T_12460_stored_12548, __frontier_12456_alt_12490, __frontier_12456_in_dense_12493, _G_T_12460, _G_stored_12464, _G_stored_12465, _G_stored_12501, _G_stored_12502, _G_stored_12531, _G_stored_12532, G, frontier, level, level_idx, unvisited, _frontier_alt_12474, __frontier_alt_12474_nnz_count_12478, ___frontier_alt_12474_nnz_count_12478_local_15119, finch_size(_frontier_12456, 0), finch_size(_frontier_12456, 1))
                ___frontier_alt_12474_nnz_count_12478_local_15119 = glam_release!(___frontier_alt_12474_nnz_count_12478_local_15119, glam_args)
                _frontier_use_dense_12479 = glam_release!(_frontier_use_dense_12479, glam_args)
                __frontier_alt_12474_stored_12485 = glam_nnz(_frontier_alt_12474, __frontier_alt_12474_nnz_count_12478, 0)
                __frontier_alt_12474_stored_12486 = glam_nnz(_frontier_alt_12474, __frontier_alt_12474_nnz_count_12478, 1)
                __frontier_alt_12474_size_12487 = glam_size(_frontier_alt_12474, 0)
                __frontier_alt_12474_size_12488 = glam_size(_frontier_alt_12474, 1)
                _frontier_use_dense_12479 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _frontier_to_sparse_12489 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_12460_stored_12467, __G_T_12460_stored_12470, __G_T_12460_stored_12515, __G_T_12460_stored_12518, __G_T_12460_stored_12545, __G_T_12460_stored_12548, __frontier_12456_alt_12490, __frontier_12456_in_dense_12493, _G_T_12460, _G_stored_12464, _G_stored_12465, _G_stored_12501, _G_stored_12502, _G_stored_12531, _G_stored_12532, _frontier_12456, _frontier_alt_12474, _frontier_to_sparse_12489, _frontier_use_dense_12479, G, frontier, level, level_idx, unvisited, ) = kernel_39ae48785631436ca7019b7f88256997(__frontier_alt_12474_stored_12485, __frontier_alt_12474_stored_12486, __frontier_alt_12474_size_12487, __frontier_alt_12474_size_12488, __G_T_12460_stored_12467, __G_T_12460_stored_12470, __G_T_12460_stored_12515, __G_T_12460_stored_12518, __G_T_12460_stored_12545, __G_T_12460_stored_12548, __frontier_12456_alt_12490, __frontier_12456_in_dense_12493, _G_T_12460, _G_stored_12464, _G_stored_12465, _G_stored_12501, _G_stored_12502, _G_stored_12531, _G_stored_12532, _frontier_12456, _frontier_alt_12474, G, frontier, level, level_idx, unvisited, _frontier_use_dense_12479, _frontier_to_sparse_12489)
                __frontier_alt_12474_size_12487 = glam_release!(__frontier_alt_12474_size_12487, glam_args)
                __frontier_alt_12474_size_12488 = glam_release!(__frontier_alt_12474_size_12488, glam_args)
                __frontier_alt_12474_stored_12485 = glam_release!(__frontier_alt_12474_stored_12485, glam_args)
                __frontier_alt_12474_stored_12486 = glam_release!(__frontier_alt_12474_stored_12486, glam_args)
                if _frontier_to_sparse_12489[]
                    _frontier_to_sparse_12489 = glam_release!(_frontier_to_sparse_12489, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_alt_12474, 0), finch_size(_frontier_alt_12474, 1), ))
                    (__G_T_12460_stored_12467, __G_T_12460_stored_12470, __G_T_12460_stored_12515, __G_T_12460_stored_12518, __G_T_12460_stored_12545, __G_T_12460_stored_12548, __frontier_12456_alt_12490, __frontier_12456_in_dense_12493, _G_T_12460, _G_stored_12464, _G_stored_12465, _G_stored_12501, _G_stored_12502, _G_stored_12531, _G_stored_12532, _frontier_12456, _frontier_alt_12474, _frontier_use_dense_12479, G, frontier, level, level_idx, unvisited, ) = kernel_1a619425b1a74b75be84dfb30f9aeaa7(_frontier_alt_12474, __G_T_12460_stored_12467, __G_T_12460_stored_12470, __G_T_12460_stored_12515, __G_T_12460_stored_12518, __G_T_12460_stored_12545, __G_T_12460_stored_12548, __frontier_12456_alt_12490, __frontier_12456_in_dense_12493, _G_T_12460, _G_stored_12464, _G_stored_12465, _G_stored_12501, _G_stored_12502, _G_stored_12531, _G_stored_12532, _frontier_12456, _frontier_use_dense_12479, G, level, level_idx, unvisited, frontier, finch_size(_frontier_alt_12474, 0), finch_size(_frontier_alt_12474, 1))
                else
                    _frontier_to_sparse_12489 = glam_release!(_frontier_to_sparse_12489, glam_args)
                end
            else
                frontier = glam_release!(frontier, glam_args)
                frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_12456, 0), finch_size(_frontier_12456, 1), ))
                (__G_T_12460_stored_12467, __G_T_12460_stored_12470, __G_T_12460_stored_12515, __G_T_12460_stored_12518, __G_T_12460_stored_12545, __G_T_12460_stored_12548, __frontier_12456_alt_12490, __frontier_12456_in_dense_12493, _G_T_12460, _G_stored_12464, _G_stored_12465, _G_stored_12501, _G_stored_12502, _G_stored_12531, _G_stored_12532, _frontier_12456, _frontier_alt_12474, _frontier_use_dense_12479, G, frontier, level, level_idx, unvisited, ) = kernel_d8f7fe4f24764e7590a2937555a9fa0b(_frontier_12456, __G_T_12460_stored_12467, __G_T_12460_stored_12470, __G_T_12460_stored_12515, __G_T_12460_stored_12518, __G_T_12460_stored_12545, __G_T_12460_stored_12548, __frontier_12456_alt_12490, __frontier_12456_in_dense_12493, _G_T_12460, _G_stored_12464, _G_stored_12465, _G_stored_12501, _G_stored_12502, _G_stored_12531, _G_stored_12532, _frontier_alt_12474, _frontier_use_dense_12479, G, level, level_idx, unvisited, frontier, finch_size(_frontier_12456, 0), finch_size(_frontier_12456, 1))
            end
        end
        _frontier_in_dense_12477 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (__G_T_12460_stored_12467, __G_T_12460_stored_12470, __G_T_12460_stored_12515, __G_T_12460_stored_12518, __G_T_12460_stored_12545, __G_T_12460_stored_12548, __frontier_12456_alt_12490, __frontier_12456_in_dense_12493, _G_T_12460, _G_stored_12464, _G_stored_12465, _G_stored_12501, _G_stored_12502, _G_stored_12531, _G_stored_12532, _frontier_12456, _frontier_alt_12474, _frontier_in_dense_12477, _frontier_use_dense_12479, G, frontier, level, level_idx, unvisited, ) = kernel_d591aa55656743d894548db5104a02ce(_frontier_use_dense_12479, level_idx, __G_T_12460_stored_12467, __G_T_12460_stored_12470, __G_T_12460_stored_12515, __G_T_12460_stored_12518, __G_T_12460_stored_12545, __G_T_12460_stored_12548, __frontier_12456_alt_12490, __frontier_12456_in_dense_12493, _G_T_12460, _G_stored_12464, _G_stored_12465, _G_stored_12501, _G_stored_12502, _G_stored_12531, _G_stored_12532, _frontier_12456, _frontier_alt_12474, G, frontier, level, unvisited, _frontier_in_dense_12477)
        if _frontier_use_dense_12479[]
            _frontier_use_dense_12479 = glam_release!(_frontier_use_dense_12479, glam_args)
            nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _nonempty_local_15388 = Finch.Scalar{false, Bool}(false)
            (__G_T_12460_stored_12467, __G_T_12460_stored_12470, __G_T_12460_stored_12515, __G_T_12460_stored_12518, __G_T_12460_stored_12545, __G_T_12460_stored_12548, __frontier_12456_alt_12490, __frontier_12456_in_dense_12493, _G_T_12460, _G_stored_12464, _G_stored_12465, _G_stored_12501, _G_stored_12502, _G_stored_12531, _G_stored_12532, _frontier_12456, _frontier_alt_12474, _frontier_in_dense_12477, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_813810ffa9df44ecb4957539ade1abbf(_frontier_alt_12474, __G_T_12460_stored_12467, __G_T_12460_stored_12470, __G_T_12460_stored_12515, __G_T_12460_stored_12518, __G_T_12460_stored_12545, __G_T_12460_stored_12548, __frontier_12456_alt_12490, __frontier_12456_in_dense_12493, _G_T_12460, _G_stored_12464, _G_stored_12465, _G_stored_12501, _G_stored_12502, _G_stored_12531, _G_stored_12532, _frontier_12456, _frontier_in_dense_12477, G, frontier, level, level_idx, unvisited, nonempty, _nonempty_local_15388, finch_size(_frontier_alt_12474, 0), finch_size(_frontier_alt_12474, 1))
            _nonempty_local_15388 = glam_release!(_nonempty_local_15388, glam_args)
        else
            _frontier_use_dense_12479 = glam_release!(_frontier_use_dense_12479, glam_args)
            nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _nonempty_local_15457 = Finch.Scalar{false, Bool}(false)
            (__G_T_12460_stored_12467, __G_T_12460_stored_12470, __G_T_12460_stored_12515, __G_T_12460_stored_12518, __G_T_12460_stored_12545, __G_T_12460_stored_12548, __frontier_12456_alt_12490, __frontier_12456_in_dense_12493, _G_T_12460, _G_stored_12464, _G_stored_12465, _G_stored_12501, _G_stored_12502, _G_stored_12531, _G_stored_12532, _frontier_12456, _frontier_alt_12474, _frontier_in_dense_12477, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_28d3aedc7abb45f5a6c0ce16ff95bfa0(frontier, __G_T_12460_stored_12467, __G_T_12460_stored_12470, __G_T_12460_stored_12515, __G_T_12460_stored_12518, __G_T_12460_stored_12545, __G_T_12460_stored_12548, __frontier_12456_alt_12490, __frontier_12456_in_dense_12493, _G_T_12460, _G_stored_12464, _G_stored_12465, _G_stored_12501, _G_stored_12502, _G_stored_12531, _G_stored_12532, _frontier_12456, _frontier_alt_12474, _frontier_in_dense_12477, G, level, level_idx, unvisited, nonempty, _nonempty_local_15457, finch_size(frontier, 0), finch_size(frontier, 1))
            _nonempty_local_15457 = glam_release!(_nonempty_local_15457, glam_args)
        end
    end
    nonempty = glam_release!(nonempty, glam_args)
    ___frontier_12456_alt_12490_nnz_count_12494 = glam_release!(___frontier_12456_alt_12490_nnz_count_12494, glam_args)
    __G_T_12460_stored_12467 = glam_release!(__G_T_12460_stored_12467, glam_args)
    __G_T_12460_stored_12470 = glam_release!(__G_T_12460_stored_12470, glam_args)
    __G_T_12460_stored_12515 = glam_release!(__G_T_12460_stored_12515, glam_args)
    __G_T_12460_stored_12518 = glam_release!(__G_T_12460_stored_12518, glam_args)
    __G_T_12460_stored_12545 = glam_release!(__G_T_12460_stored_12545, glam_args)
    __G_T_12460_stored_12548 = glam_release!(__G_T_12460_stored_12548, glam_args)
    __frontier_12456_alt_12490 = glam_release!(__frontier_12456_alt_12490, glam_args)
    __frontier_alt_12474_nnz_count_12478 = glam_release!(__frontier_alt_12474_nnz_count_12478, glam_args)
    _G_T_12460 = glam_release!(_G_T_12460, glam_args)
    _G_stored_12464 = glam_release!(_G_stored_12464, glam_args)
    _G_stored_12465 = glam_release!(_G_stored_12465, glam_args)
    _G_stored_12501 = glam_release!(_G_stored_12501, glam_args)
    _G_stored_12502 = glam_release!(_G_stored_12502, glam_args)
    _G_stored_12531 = glam_release!(_G_stored_12531, glam_args)
    _G_stored_12532 = glam_release!(_G_stored_12532, glam_args)
    _frontier_12456 = glam_release!(_frontier_12456, glam_args)
    _frontier_alt_12474 = glam_release!(_frontier_alt_12474, glam_args)
    _unvisited_nnz_count_12468 = glam_release!(_unvisited_nnz_count_12468, glam_args)
    frontier = glam_release!(frontier, glam_args)
    level_idx = glam_release!(level_idx, glam_args)
    unvisited = glam_release!(unvisited, glam_args)
    if _frontier_in_dense_12477[]
        _frontier_in_dense_12477 = glam_release!(_frontier_in_dense_12477, glam_args)
    else
        _frontier_in_dense_12477 = glam_release!(_frontier_in_dense_12477, glam_args)
    end
    if __frontier_12456_in_dense_12493[]
        __frontier_12456_in_dense_12493 = glam_release!(__frontier_12456_in_dense_12493, glam_args)
    else
        __frontier_12456_in_dense_12493 = glam_release!(__frontier_12456_in_dense_12493, glam_args)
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
