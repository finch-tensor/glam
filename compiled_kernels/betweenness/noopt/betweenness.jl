module Glam_betweenness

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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_nnz_count#17824 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_nnz_count#17824_local#18025 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, #unvisited_nnz_count#17824
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v4 = Finch.Tensor(Finch.SparseHashLevel{Int64}(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(UInt8[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Tuple{Int64,Int64,UInt8}[]), (1, 2)), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Int[0])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v12 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = 1
        v15 = 1
        v18 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_8ec23b7c6588454196690dd40717e1bb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v18,v19)
        v9 .= 0.0
        for v33 = 1:v14
            for v34 = 1:v15
                let v35 = v0[v34,v33]
                    if !isequal(ifelse(v35,1.0,0.0),0.0)
                        v9[v34,v33] <<Finch.initwrite(0.0)>>= ifelse(v35,1.0,0.0)
                    end
                end
            end
        end
        v1 .= 0.0
        v13 .= 0
        for v36 = 1:v18
            for v37 = 1:v19
                v2[v37,v36] := true
                v13[] += !isequal(true,false)
            end
        end
        v10[] := 0
        v11[] := true
        v12 .= 0
        v12[] := v13[]
        return v3,v4,v5,v6,v10,v9,v7,v11,v1,v2,v8,v12
    end
end)

# block kernel 1
# arguments: #frontier#17793 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#17804 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#17807 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier#17793, #frontier_alt#17804, #frontier_in_dense#17807, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v3 = Finch.Tensor(Finch.SparseHashLevel{Int64}(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(UInt8[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Tuple{Int64,Int64,UInt8}[]), (1, 2)), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Int[0])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
    Finch.@finch_kernel function kernel_79f0901319064c208d27ffc98e829ded(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13[] := false
        return v0,v1,v13,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 2
# arguments: #frontier#17793 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#17804 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#17807 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#17820 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#17823 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier#17793, #frontier_alt#17804, #frontier_in_dense#17807, #unvisited_alt#17820, #unvisited_in_dense#17823, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v5 = Finch.Tensor(Finch.SparseHashLevel{Int64}(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(UInt8[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Tuple{Int64,Int64,UInt8}[]), (1, 2)), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Int[0])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
    Finch.@finch_kernel function kernel_28b4d05dd8b24735939ffbbb0e054544(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v15[] := true
        return v0,v1,v2,v3,v15,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 3
# arguments: ##frontier#17793_alt#17868 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier#17793 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#17804 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#17807 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#17820 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#17823 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#17793_in_dense#17871 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#17793_alt#17868, ##frontier#17793_in_dense#17871, #frontier#17793, #frontier_alt#17804, #frontier_in_dense#17807, #unvisited_alt#17820, #unvisited_in_dense#17823, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v7 = Finch.Tensor(Finch.SparseHashLevel{Int64}(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(UInt8[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Tuple{Int64,Int64,UInt8}[]), (1, 2)), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Int[0])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v13 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
    Finch.@finch_kernel function kernel_cb3c749ec3024eb2bae9c9824167c165(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v17[] := false
        return v0,v17,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 4
# arguments: d :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#17793_alt#17868 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#17879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17880 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17894 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17895 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17910 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17924 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#17793 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#17804 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#17807 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#17820 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#17823 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#17793_alt#17868, #G_stored#17879, #G_stored#17880, #G_stored#17894, #G_stored#17895, #G_stored#17909, #G_stored#17910, #G_stored#17924, #G_stored#17925, #frontier#17793, #frontier_alt#17804, #frontier_in_dense#17807, #unvisited_alt#17820, #unvisited_in_dense#17823, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v16 = Finch.Tensor(Finch.SparseHashLevel{Int64}(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(UInt8[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Tuple{Int64,Int64,UInt8}[]), (1, 2)), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Int[0])))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
    Finch.@finch_kernel function kernel_e458d15dcb1f4e24b31314425c0ddc4d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v0[] += 1
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v0,v19,v20,v21,v22,v23
    end
end)

# block kernel 5
# arguments: paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#17804 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), ##frontier#17793_alt#17868 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#17879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17880 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17894 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17895 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17910 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17924 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#17793 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#17820 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#17823 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #init_arg#17800 :: FiberTensorFType(ElementLevelFType(fv=0)), ##init_arg#17800_local#18343 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##frontier#17793_alt#17868, #G_stored#17879, #G_stored#17880, #G_stored#17894, #G_stored#17895, #G_stored#17909, #G_stored#17910, #G_stored#17924, #G_stored#17925, #frontier#17793, #frontier_alt#17804, #unvisited_alt#17820, #unvisited_in_dense#17823, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v3 = Finch.Tensor(Finch.SparseHashLevel{Int64}(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(UInt8[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Tuple{Int64,Int64,UInt8}[]), (1, 2)), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Int[0])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v23 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v24 = Finch.Scalar{0, Int64}(0)
        v25 = 1
        v26 = 1
    Finch.@finch_kernel function kernel_55a4313886f845b08d325ccc7578355a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26)
        v24 .= 0
        v24[] := v23[]
        for v50 = 1:v25
            for v51 = 1:v26
                v0[v51,v50] += v1[v51,v50]
            end
        end
        v24[] := (v2[] - 1)
        for v52 = 1:v25
            for v53 = 1:v26
                let v54 = v1[v53,v52]
                    if !isequal((v54 > 0.0),false)
                        v3[v53,v52,identity(v24[] + 1)] <<Finch.initwrite(false)>>= (v54 > 0.0)
                    end
                end
            end
        end
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v1,v14,v15,v16,v3,v17,v18,v2,v19,v20,v0,v21,v22
    end
end)

# block kernel 6
# arguments: #unvisited_stored#17828 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#17829 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#17826 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#17827 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#17793_alt#17868 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#17879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17880 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17894 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17895 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17910 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17924 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#17793 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#17804 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#17820 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_est#17830 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#17825 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#17793_alt#17868, #G_stored#17879, #G_stored#17880, #G_stored#17894, #G_stored#17895, #G_stored#17909, #G_stored#17910, #G_stored#17924, #G_stored#17925, #frontier#17793, #frontier_alt#17804, #unvisited_alt#17820, #unvisited_use_dense#17825, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v17 = Finch.Tensor(Finch.SparseHashLevel{Int64}(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(UInt8[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Tuple{Int64,Int64,UInt8}[]), (1, 2)), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Int[0])))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v22 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v26 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v27 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
    Finch.@finch_kernel function kernel_15b22390e69d4bc783f6fe47814b3925(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
        v26[] := min((v0[] * v1[]),(v2[] * v3[]))
        v27[] := (v26[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v27,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25
    end
end)

# block kernel 7
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#17804 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#17793_alt#17868 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#17879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17880 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17894 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17895 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17910 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17924 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#17793 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#17820 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_nnz_count#17824 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_nnz_delta#18580 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_nnz_delta#18580_local#18658 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##frontier#17793_alt#17868, #G_stored#17879, #G_stored#17880, #G_stored#17894, #G_stored#17895, #G_stored#17909, #G_stored#17910, #G_stored#17924, #G_stored#17925, #frontier#17793, #frontier_alt#17804, #unvisited_alt#17820, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, #unvisited_nnz_count#17824
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v14 = Finch.Tensor(Finch.SparseHashLevel{Int64}(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(UInt8[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Tuple{Int64,Int64,UInt8}[]), (1, 2)), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Int[0])))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v22 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v23 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v24 = Finch.Scalar{0, Int64}(0)
        v25 = 1
        v26 = 1
    Finch.@finch_kernel function kernel_39c619b7984842ecaa85ceab0dbcafdc(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26)
        v24 .= 0
        for v50 = 1:v25
            for v51 = 1:v26
                v24[] += Finch.logical_and(v0[v51,v50],iszero(isequal(v1[v51,v50],0.0)))
            end
        end
        v22[] += -(v24[])
        for v52 = 1:v25
            for v53 = 1:v26
                v0[v53,v52] <<Finch.logical_and>>= isequal(v1[v53,v52],0.0)
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v1,v12,v13,v14,v15,v16,v17,v18,v19,v20,v0,v21,v22
    end
end)

# block kernel 8
# arguments: #unvisited_stored#17831 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#17832 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#17833 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#17834 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#17793_alt#17868 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#17879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17880 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17894 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17895 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17910 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17924 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#17793 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#17804 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#17820 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#17825 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#17835 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#17793_alt#17868, #G_stored#17879, #G_stored#17880, #G_stored#17894, #G_stored#17895, #G_stored#17909, #G_stored#17910, #G_stored#17924, #G_stored#17925, #frontier#17793, #frontier_alt#17804, #unvisited_alt#17820, #unvisited_to_sparse#17835, #unvisited_use_dense#17825, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v17 = Finch.Tensor(Finch.SparseHashLevel{Int64}(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(UInt8[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Tuple{Int64,Int64,UInt8}[]), (1, 2)), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Int[0])))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v22 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v26 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v27 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
    Finch.@finch_kernel function kernel_2ed154c3bda84e829b1d4e871ab804e2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
        v26[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v27 .= false
        v27[] <<Finch.initwrite(false)>>= iszero(v26[])
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v27,v26,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25
    end
end)

# block kernel 9
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#17793_alt#17868 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#17879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17880 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17894 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17895 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17910 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17924 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#17793 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#17804 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#17825 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#17820 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#17793_alt#17868, #G_stored#17879, #G_stored#17880, #G_stored#17894, #G_stored#17895, #G_stored#17909, #G_stored#17910, #G_stored#17924, #G_stored#17925, #frontier#17793, #frontier_alt#17804, #unvisited_alt#17820, #unvisited_use_dense#17825, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v14 = Finch.Tensor(Finch.SparseHashLevel{Int64}(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(UInt8[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Tuple{Int64,Int64,UInt8}[]), (1, 2)), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Int[0])))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v23 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_51ea0c2ac7f14fa6bc65d46b20fd338f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v22 .= false
        for v48 = 1:v23
            for v49 = 1:v24
                let v50 = v0[v49,v48]
                    if !isequal(v50,false)
                        v22[v49,v48] <<Finch.initwrite(false)>>= v50
                    end
                end
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v22,v12,v13,v14,v15,v16,v17,v18,v19,v20,v0,v21
    end
end)

# block kernel 10
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#17804 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#17793_alt#17868 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#17879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17880 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17894 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17895 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17910 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17924 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#17793 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#17825 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#17820 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#17793_alt#17868, #G_stored#17879, #G_stored#17880, #G_stored#17894, #G_stored#17895, #G_stored#17909, #G_stored#17910, #G_stored#17924, #G_stored#17925, #frontier#17793, #frontier_alt#17804, #unvisited_alt#17820, #unvisited_use_dense#17825, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v14 = Finch.Tensor(Finch.SparseHashLevel{Int64}(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(UInt8[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Tuple{Int64,Int64,UInt8}[]), (1, 2)), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Int[0])))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v23 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_e984b6decd6c4bcdac9c84053a462a75(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v22 .= false
        for v48 = 1:v23
            for v49 = 1:v24
                let v50 = v1[v49,v48]
                    let v51 = v0[v49,v48]
                        if !isequal(Finch.logical_and(v51,isequal(v50,0.0)),false)
                            v22[v49,v48] <<Finch.initwrite(false)>>= Finch.logical_and(v51,isequal(v50,0.0))
                        end
                    end
                end
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v1,v22,v12,v13,v14,v15,v16,v17,v18,v19,v20,v0,v21
    end
end)

# block kernel 11
# arguments: ##unvisited_alt#17820_stored#17838 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#17820_stored#17839 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#17836 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#17837 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#17793_alt#17868 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#17879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17880 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17894 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17895 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17910 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17924 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#17793 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#17804 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#17820 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_est#17840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#17825 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#17793_alt#17868, #G_stored#17879, #G_stored#17880, #G_stored#17894, #G_stored#17895, #G_stored#17909, #G_stored#17910, #G_stored#17924, #G_stored#17925, #frontier#17793, #frontier_alt#17804, #unvisited_alt#17820, #unvisited_use_dense#17825, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_15b22390e69d4bc783f6fe47814b3925

# block kernel 12
# arguments: #unvisited_alt#17820 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#17804 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#17793_alt#17868 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#17879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17880 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17894 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17895 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17910 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17924 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#17793 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #unvisited_nnz_count#17824 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_nnz_count#17824_local#19042 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##frontier#17793_alt#17868, #G_stored#17879, #G_stored#17880, #G_stored#17894, #G_stored#17895, #G_stored#17909, #G_stored#17910, #G_stored#17924, #G_stored#17925, #frontier#17793, #frontier_alt#17804, #unvisited_alt#17820, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, #unvisited_nnz_count#17824
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v13 = Finch.Tensor(Finch.SparseHashLevel{Int64}(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(UInt8[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Tuple{Int64,Int64,UInt8}[]), (1, 2)), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Int[0])))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v22 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v23 = Finch.Scalar{0, Int64}(0)
        v24 = 1
        v25 = 1
    Finch.@finch_kernel function kernel_add797ce1a304df3a07db559be369698(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25)
        v21 .= false
        v23 .= 0
        for v49 = 1:v24
            for v50 = 1:v25
                let v51 = v1[v50,v49]
                    let v52 = v0[v50,v49]
                        v21[v50,v49] <<Finch.initwrite(false)>>= Finch.logical_and(v52,isequal(v51,0.0))
                        v23[] += !isequal(Finch.logical_and(v52,isequal(v51,0.0)),false)
                    end
                end
            end
        end
        v22 .= 0
        v22[] := v23[]
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v1,v0,v12,v13,v14,v15,v16,v17,v18,v19,v21,v20,v22
    end
end)

# block kernel 13
# arguments: #unvisited_stored#17841 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#17842 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#17843 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#17844 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#17793_alt#17868 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#17879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17880 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17894 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17895 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17910 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17924 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#17793 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#17804 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#17820 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#17825 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#17845 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#17793_alt#17868, #G_stored#17879, #G_stored#17880, #G_stored#17894, #G_stored#17895, #G_stored#17909, #G_stored#17910, #G_stored#17924, #G_stored#17925, #frontier#17793, #frontier_alt#17804, #unvisited_alt#17820, #unvisited_to_sparse#17845, #unvisited_use_dense#17825, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_2ed154c3bda84e829b1d4e871ab804e2

# block kernel 14
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#17793_alt#17868 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#17879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17880 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17894 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17895 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17910 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17924 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#17793 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#17804 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#17825 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#17820 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#17793_alt#17868, #G_stored#17879, #G_stored#17880, #G_stored#17894, #G_stored#17895, #G_stored#17909, #G_stored#17910, #G_stored#17924, #G_stored#17925, #frontier#17793, #frontier_alt#17804, #unvisited_alt#17820, #unvisited_use_dense#17825, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_51ea0c2ac7f14fa6bc65d46b20fd338f

# block kernel 15
# arguments: #unvisited_alt#17820 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#17804 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#17793_alt#17868 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#17879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17880 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17894 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17895 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17910 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17924 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#17793 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#17825 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#17793_alt#17868, #G_stored#17879, #G_stored#17880, #G_stored#17894, #G_stored#17895, #G_stored#17909, #G_stored#17910, #G_stored#17924, #G_stored#17925, #frontier#17793, #frontier_alt#17804, #unvisited_alt#17820, #unvisited_use_dense#17825, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v14 = Finch.Tensor(Finch.SparseHashLevel{Int64}(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(UInt8[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Tuple{Int64,Int64,UInt8}[]), (1, 2)), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Int[0])))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v23 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_a28329fee7b74ad8bdde073d28f999b6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        for v48 = 1:v23
            for v49 = 1:v24
                v0[v49,v48] <<Finch.logical_and>>= isequal(v1[v49,v48],0.0)
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v1,v0,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22
    end
end)

# block kernel 16
# arguments: #unvisited_use_dense#17825 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#17793_alt#17868 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#17879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17880 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17894 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17895 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17910 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17924 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#17793 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#17804 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#17820 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#17823 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#17793_alt#17868, #G_stored#17879, #G_stored#17880, #G_stored#17894, #G_stored#17895, #G_stored#17909, #G_stored#17910, #G_stored#17924, #G_stored#17925, #frontier#17793, #frontier_alt#17804, #unvisited_alt#17820, #unvisited_in_dense#17823, #unvisited_use_dense#17825, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v14 = Finch.Tensor(Finch.SparseHashLevel{Int64}(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(UInt8[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Tuple{Int64,Int64,UInt8}[]), (1, 2)), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Int[0])))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v23 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
    Finch.@finch_kernel function kernel_326353853fe949518cfb8fb03060075e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v23 .= false
        v23[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v23,v0,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22
    end
end)

# block kernel 17
# arguments: ##frontier_alt#17804_stored#17876 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#17877 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#17804_stored#17878 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17880 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#17881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#17793_alt#17868_size#17874 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#17793_alt#17868_size#17875 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#17793_alt#17868 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#17894 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17895 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17910 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17924 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#17793 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#17804 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#17820 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#17823 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#17793_est#17882 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#17793_use_dense#17873 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#17793_alt#17868, ##frontier#17793_use_dense#17873, #G_stored#17879, #G_stored#17880, #G_stored#17894, #G_stored#17895, #G_stored#17909, #G_stored#17910, #G_stored#17924, #G_stored#17925, #frontier#17793, #frontier_alt#17804, #unvisited_alt#17820, #unvisited_in_dense#17823, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v20 = Finch.Tensor(Finch.SparseHashLevel{Int64}(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(UInt8[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Tuple{Int64,Int64,UInt8}[]), (1, 2)), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Int[0])))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v23 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v25 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v27 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v29 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v30 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
    Finch.@finch_kernel function kernel_507e336eb615458ca8bcc05b0073c911(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
        v29[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1)),(v6[] * v7[]))
        v30[] := (v29[] > (0.04 * (v6[] * v7[])))
        return v8,v30,v3,v4,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28
    end
end)

# block kernel 18
# arguments: #frontier_alt#17804 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_stored#17879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17880 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17894 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17895 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17910 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17924 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#17793 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#17820 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#17823 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#17793_alt#17868 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#17793_alt#17868_nnz_count#17872 :: FiberTensorFType(ElementLevelFType(fv=0)), ####frontier#17793_alt#17868_nnz_count#17872_local#19437 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##frontier#17793_alt#17868, #G_stored#17879, #G_stored#17880, #G_stored#17894, #G_stored#17895, #G_stored#17909, #G_stored#17910, #G_stored#17924, #G_stored#17925, #frontier#17793, #frontier_alt#17804, #unvisited_alt#17820, #unvisited_in_dense#17823, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#17793_alt#17868_nnz_count#17872
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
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
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v14 = Finch.Tensor(Finch.SparseHashLevel{Int64}(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(UInt8[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Tuple{Int64,Int64,UInt8}[]), (1, 2)), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Int[0])))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v23 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v24 = Finch.Scalar{0, Int64}(0)
        v25 = 1
        v26 = 1
        v28 = 1
    Finch.@finch_kernel function kernel_d571e64d08624bc58cfb5f4a41f1d90c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v28)
        v22 .= 0.0
        for v50 = 1:v25
            for v51 = 1:v26
                let v52 = v0[v51,v50]
                    if !isequal(v52,0.0)
                        for v53 = 1:v28
                            v22[v53,v50] += ((v52 * v1[v53,v51]) * v2[v53,v50])
                        end
                    end
                end
            end
        end
        v24 .= 0
        for v54 = 1:v25
            for v55 = 1:v28
                v24[] += !isequal(v22[v55,v54],0.0)
            end
        end
        v23 .= 0
        v23[] := v24[]
        return v22,v3,v4,v5,v6,v7,v8,v9,v10,v11,v0,v12,v13,v1,v14,v15,v16,v17,v18,v19,v20,v2,v21,v23
    end
end)

# block kernel 19
# arguments: ###frontier#17793_alt#17868_stored#17883 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#17793_alt#17868_stored#17884 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#17793_alt#17868_size#17885 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#17793_alt#17868_size#17886 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#17793_alt#17868 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#17879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17880 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17894 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17895 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17910 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17924 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#17793 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#17804 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#17820 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#17823 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#17793_use_dense#17873 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#17793_to_sparse#17887 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#17793_alt#17868, ##frontier#17793_to_sparse#17887, ##frontier#17793_use_dense#17873, #G_stored#17879, #G_stored#17880, #G_stored#17894, #G_stored#17895, #G_stored#17909, #G_stored#17910, #G_stored#17924, #G_stored#17925, #frontier#17793, #frontier_alt#17804, #unvisited_alt#17820, #unvisited_in_dense#17823, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v18 = Finch.Tensor(Finch.SparseHashLevel{Int64}(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(UInt8[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Tuple{Int64,Int64,UInt8}[]), (1, 2)), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Int[0])))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v23 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v27 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v28 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
    Finch.@finch_kernel function kernel_d2db28de0edc4b2f9feb7ced412104f2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28)
        v27[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v28 .= false
        v28[] <<Finch.initwrite(false)>>= iszero(v27[])
        return v4,v28,v27,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26
    end
end)

# block kernel 20
# arguments: ##frontier#17793_alt#17868 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#17793_use_dense#17873 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#17879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17880 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17894 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17895 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17910 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17924 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#17804 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#17820 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#17823 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#17793 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#17793_alt#17868, ##frontier#17793_use_dense#17873, #G_stored#17879, #G_stored#17880, #G_stored#17894, #G_stored#17895, #G_stored#17909, #G_stored#17910, #G_stored#17924, #G_stored#17925, #frontier#17793, #frontier_alt#17804, #unvisited_alt#17820, #unvisited_in_dense#17823, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v14 = Finch.Tensor(Finch.SparseHashLevel{Int64}(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(UInt8[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Tuple{Int64,Int64,UInt8}[]), (1, 2)), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Int[0])))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v24 = 1
        v25 = 1
    Finch.@finch_kernel function kernel_b9f94a1719984e0f94d2417c438f02c3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25)
        v23 .= 0.0
        for v49 = 1:v24
            for v50 = 1:v25
                let v51 = v0[v50,v49]
                    if !isequal(v51,0.0)
                        v23[v50,v49] <<Finch.initwrite(0.0)>>= v51
                    end
                end
            end
        end
        return v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v23,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22
    end
end)

# block kernel 21
# arguments: #frontier_alt#17804 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#17793_alt#17868 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#17793_use_dense#17873 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#17879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17880 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17894 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17895 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17910 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17924 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_alt#17820 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#17823 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#17793 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#17793_alt#17868, ##frontier#17793_use_dense#17873, #G_stored#17879, #G_stored#17880, #G_stored#17894, #G_stored#17895, #G_stored#17909, #G_stored#17910, #G_stored#17924, #G_stored#17925, #frontier#17793, #frontier_alt#17804, #unvisited_alt#17820, #unvisited_in_dense#17823, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v15 = Finch.Tensor(Finch.SparseHashLevel{Int64}(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(UInt8[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Tuple{Int64,Int64,UInt8}[]), (1, 2)), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Int[0])))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v24 = 1
        v25 = 1
        v27 = 1
    Finch.@finch_kernel function kernel_d17bf86a9b874a729d04564b66af908e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v27)
        v23 .= 0.0
        for v49 = 1:v24
            for v50 = 1:v25
                let v51 = v0[v50,v49]
                    if !isequal(v51,0.0)
                        for v52 = 1:v27
                            let v53 = v2[v52,v49]
                                let v54 = v1[v52,v50]
                                    if !isequal(((v51 * v54) * v53),0.0)
                                        v23[v52,v49] += ((v51 * v54) * v53)
                                    end
                                end
                            end
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v23,v0,v13,v14,v1,v15,v16,v17,v18,v19,v20,v21,v2,v22
    end
end)

# block kernel 22
# arguments: ##frontier#17793_use_dense#17873 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#17793_alt#17868 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#17879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17880 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17894 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17895 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17910 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17924 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#17793 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#17804 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#17820 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#17823 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#17793_in_dense#17871 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#17793_alt#17868, ##frontier#17793_in_dense#17871, #G_stored#17879, #G_stored#17880, #G_stored#17894, #G_stored#17895, #G_stored#17909, #G_stored#17910, #G_stored#17924, #G_stored#17925, #frontier#17793, #frontier_alt#17804, #unvisited_alt#17820, #unvisited_in_dense#17823, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v15 = Finch.Tensor(Finch.SparseHashLevel{Int64}(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(UInt8[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Tuple{Int64,Int64,UInt8}[]), (1, 2)), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Int[0])))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v24 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
    Finch.@finch_kernel function kernel_562d7533353749e1a31d08299a52f015(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v24 .= false
        v24[] <<Finch.initwrite(false)>>= v0[]
        return v1,v24,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23
    end
end)

# block kernel 23
# arguments: ##frontier_alt#17804_stored#17891 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#17820_stored#17892 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#17804_stored#17893 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17894 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17895 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#17820_stored#17896 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#17793_alt#17868_size#17889 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#17793_alt#17868_size#17890 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#17793_alt#17868 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#17879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17880 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17910 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17924 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#17793 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#17804 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#17820 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#17823 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#17793_est#17897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#17793_use_dense#17888 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#17793_alt#17868, ##frontier#17793_use_dense#17888, #G_stored#17879, #G_stored#17880, #G_stored#17894, #G_stored#17895, #G_stored#17909, #G_stored#17910, #G_stored#17924, #G_stored#17925, #frontier#17793, #frontier_alt#17804, #unvisited_alt#17820, #unvisited_in_dense#17823, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v20 = Finch.Tensor(Finch.SparseHashLevel{Int64}(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(UInt8[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Tuple{Int64,Int64,UInt8}[]), (1, 2)), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Int[0])))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v23 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v25 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v27 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v29 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v30 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
    Finch.@finch_kernel function kernel_730fa82629e242b080d703c3ba719030(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
        v29[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1)),(v6[] * v7[]))
        v30[] := (v29[] > (0.04 * (v6[] * v7[])))
        return v8,v30,v9,v10,v3,v4,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28
    end
end)

# block kernel 24
# arguments: #frontier_alt#17804 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#17820 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #G_stored#17879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17880 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17894 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17895 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17910 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17924 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#17793 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#17823 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#17793_alt#17868 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#17793_alt#17868_nnz_count#17872 :: FiberTensorFType(ElementLevelFType(fv=0)), ####frontier#17793_alt#17868_nnz_count#17872_local#19914 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##frontier#17793_alt#17868, #G_stored#17879, #G_stored#17880, #G_stored#17894, #G_stored#17895, #G_stored#17909, #G_stored#17910, #G_stored#17924, #G_stored#17925, #frontier#17793, #frontier_alt#17804, #unvisited_alt#17820, #unvisited_in_dense#17823, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#17793_alt#17868_nnz_count#17872
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v13 = Finch.Tensor(Finch.SparseHashLevel{Int64}(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(UInt8[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Tuple{Int64,Int64,UInt8}[]), (1, 2)), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Int[0])))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v23 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v24 = Finch.Scalar{0, Int64}(0)
        v25 = 1
        v26 = 1
        v28 = 1
    Finch.@finch_kernel function kernel_515be0a327d54d04aee8d04c757f3f38(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v28)
        v22 .= 0.0
        for v50 = 1:v25
            for v51 = 1:v26
                let v52 = v0[v51,v50]
                    if !isequal(v52,0.0)
                        for v53 = 1:v28
                            v22[v53,v50] += ((v52 * v1[v53,v51]) * v2[Finch.follow(v53),v50])
                        end
                    end
                end
            end
        end
        v24 .= 0
        for v54 = 1:v25
            for v55 = 1:v28
                v24[] += !isequal(v22[v55,v54],0.0)
            end
        end
        v23 .= 0
        v23[] := v24[]
        return v22,v3,v4,v5,v6,v7,v8,v9,v10,v11,v0,v2,v12,v1,v13,v14,v15,v16,v17,v18,v19,v20,v21,v23
    end
end)

# block kernel 25
# arguments: ###frontier#17793_alt#17868_stored#17898 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#17793_alt#17868_stored#17899 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#17793_alt#17868_size#17900 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#17793_alt#17868_size#17901 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#17793_alt#17868 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#17879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17880 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17894 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17895 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17910 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17924 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#17793 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#17804 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#17820 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#17823 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#17793_use_dense#17888 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#17793_to_sparse#17902 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#17793_alt#17868, ##frontier#17793_to_sparse#17902, ##frontier#17793_use_dense#17888, #G_stored#17879, #G_stored#17880, #G_stored#17894, #G_stored#17895, #G_stored#17909, #G_stored#17910, #G_stored#17924, #G_stored#17925, #frontier#17793, #frontier_alt#17804, #unvisited_alt#17820, #unvisited_in_dense#17823, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_d2db28de0edc4b2f9feb7ced412104f2

# block kernel 26
# arguments: ##frontier#17793_alt#17868 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#17793_use_dense#17888 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#17879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17880 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17894 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17895 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17910 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17924 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#17804 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#17820 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#17823 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#17793 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#17793_alt#17868, ##frontier#17793_use_dense#17888, #G_stored#17879, #G_stored#17880, #G_stored#17894, #G_stored#17895, #G_stored#17909, #G_stored#17910, #G_stored#17924, #G_stored#17925, #frontier#17793, #frontier_alt#17804, #unvisited_alt#17820, #unvisited_in_dense#17823, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_b9f94a1719984e0f94d2417c438f02c3

# block kernel 27
# arguments: #frontier_alt#17804 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#17820 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#17793_alt#17868 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#17793_use_dense#17888 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#17879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17880 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17894 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17895 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17910 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17924 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_in_dense#17823 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#17793 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#17793_alt#17868, ##frontier#17793_use_dense#17888, #G_stored#17879, #G_stored#17880, #G_stored#17894, #G_stored#17895, #G_stored#17909, #G_stored#17910, #G_stored#17924, #G_stored#17925, #frontier#17793, #frontier_alt#17804, #unvisited_alt#17820, #unvisited_in_dense#17823, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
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
        v14 = Finch.Tensor(Finch.SparseHashLevel{Int64}(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(UInt8[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Tuple{Int64,Int64,UInt8}[]), (1, 2)), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Int[0])))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v24 = 1
        v25 = 1
        v27 = 1
    Finch.@finch_kernel function kernel_d4ff72175b444fbea3de2f9a298ff5aa(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v27)
        v23 .= 0.0
        for v49 = 1:v24
            for v50 = 1:v25
                let v51 = v0[v50,v49]
                    if !isequal(v51,0.0)
                        for v52 = 1:v27
                            let v53 = v2[Finch.follow(v52),v49]
                                let v54 = v1[v52,v50]
                                    if !isequal(((v51 * v54) * v53),0.0)
                                        v23[v52,v49] += ((v51 * v54) * v53)
                                    end
                                end
                            end
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v23,v0,v2,v13,v1,v14,v15,v16,v17,v18,v19,v20,v21,v22
    end
end)

# block kernel 28
# arguments: ##frontier#17793_use_dense#17888 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#17793_alt#17868 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#17879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17880 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17894 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17895 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17910 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17924 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#17793 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#17804 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#17820 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#17823 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#17793_in_dense#17871 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#17793_alt#17868, ##frontier#17793_in_dense#17871, #G_stored#17879, #G_stored#17880, #G_stored#17894, #G_stored#17895, #G_stored#17909, #G_stored#17910, #G_stored#17924, #G_stored#17925, #frontier#17793, #frontier_alt#17804, #unvisited_alt#17820, #unvisited_in_dense#17823, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_562d7533353749e1a31d08299a52f015

# block kernel 29
# arguments: paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), ##frontier#17793_alt#17868 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#17879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17880 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17894 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17895 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17910 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17924 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#17793 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#17804 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#17820 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#17823 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #init_arg#17800 :: FiberTensorFType(ElementLevelFType(fv=0)), ##init_arg#17800_local#18423 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##frontier#17793_alt#17868, #G_stored#17879, #G_stored#17880, #G_stored#17894, #G_stored#17895, #G_stored#17909, #G_stored#17910, #G_stored#17924, #G_stored#17925, #frontier#17793, #frontier_alt#17804, #unvisited_alt#17820, #unvisited_in_dense#17823, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v3 = Finch.Tensor(Finch.SparseHashLevel{Int64}(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(UInt8[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Tuple{Int64,Int64,UInt8}[]), (1, 2)), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Int[0])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v23 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v24 = Finch.Scalar{0, Int64}(0)
        v25 = 1
        v26 = 1
    Finch.@finch_kernel function kernel_7c81919a74564d4490fcb7f89f895305(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26)
        v24 .= 0
        v24[] := v23[]
        for v50 = 1:v25
            for v51 = 1:v26
                v0[v51,v50] += v1[v51,v50]
            end
        end
        v24[] := (v2[] - 1)
        for v52 = 1:v25
            for v53 = 1:v26
                let v54 = v1[v53,v52]
                    if !isequal((v54 > 0.0),false)
                        v3[v53,v52,identity(v24[] + 1)] <<Finch.initwrite(false)>>= (v54 > 0.0)
                    end
                end
            end
        end
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v3,v18,v19,v2,v1,v20,v0,v21,v22
    end
end)

# block kernel 30
# arguments: #unvisited_stored#17849 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#17850 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#17847 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#17848 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#17793_alt#17868 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#17879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17880 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17894 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17895 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17910 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17924 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#17793 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#17804 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#17820 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_est#17851 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#17846 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#17793_alt#17868, #G_stored#17879, #G_stored#17880, #G_stored#17894, #G_stored#17895, #G_stored#17909, #G_stored#17910, #G_stored#17924, #G_stored#17925, #frontier#17793, #frontier_alt#17804, #unvisited_alt#17820, #unvisited_use_dense#17846, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_15b22390e69d4bc783f6fe47814b3925

# block kernel 31
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#17793_alt#17868 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#17879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17880 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17894 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17895 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17910 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17924 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#17793 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#17804 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#17820 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_nnz_count#17824 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_nnz_delta#20380 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_nnz_delta#20380_local#20458 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##frontier#17793_alt#17868, #G_stored#17879, #G_stored#17880, #G_stored#17894, #G_stored#17895, #G_stored#17909, #G_stored#17910, #G_stored#17924, #G_stored#17925, #frontier#17793, #frontier_alt#17804, #unvisited_alt#17820, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, #unvisited_nnz_count#17824
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v15 = Finch.Tensor(Finch.SparseHashLevel{Int64}(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(UInt8[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Tuple{Int64,Int64,UInt8}[]), (1, 2)), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Int[0])))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v19 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v22 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v23 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v24 = Finch.Scalar{0, Int64}(0)
        v25 = 1
        v26 = 1
    Finch.@finch_kernel function kernel_3e960ac2f7094066a01bedcd4275718c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26)
        v24 .= 0
        for v50 = 1:v25
            for v51 = 1:v26
                v24[] += Finch.logical_and(v0[v51,v50],iszero(isequal(v1[v51,v50],0.0)))
            end
        end
        v22[] += -(v24[])
        for v52 = 1:v25
            for v53 = 1:v26
                v0[v53,v52] <<Finch.logical_and>>= isequal(v1[v53,v52],0.0)
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v1,v19,v20,v0,v21,v22
    end
end)

# block kernel 32
# arguments: #unvisited_stored#17852 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#17853 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#17854 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#17855 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#17793_alt#17868 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#17879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17880 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17894 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17895 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17910 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17924 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#17793 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#17804 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#17820 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#17846 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#17856 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#17793_alt#17868, #G_stored#17879, #G_stored#17880, #G_stored#17894, #G_stored#17895, #G_stored#17909, #G_stored#17910, #G_stored#17924, #G_stored#17925, #frontier#17793, #frontier_alt#17804, #unvisited_alt#17820, #unvisited_to_sparse#17856, #unvisited_use_dense#17846, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_2ed154c3bda84e829b1d4e871ab804e2

# block kernel 33
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#17793_alt#17868 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#17879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17880 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17894 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17895 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17910 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17924 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#17793 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#17804 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#17846 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#17820 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#17793_alt#17868, #G_stored#17879, #G_stored#17880, #G_stored#17894, #G_stored#17895, #G_stored#17909, #G_stored#17910, #G_stored#17924, #G_stored#17925, #frontier#17793, #frontier_alt#17804, #unvisited_alt#17820, #unvisited_use_dense#17846, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_51ea0c2ac7f14fa6bc65d46b20fd338f

# block kernel 34
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#17793_alt#17868 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#17879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17880 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17894 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17895 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17910 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17924 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#17793 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#17804 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#17846 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#17820 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#17793_alt#17868, #G_stored#17879, #G_stored#17880, #G_stored#17894, #G_stored#17895, #G_stored#17909, #G_stored#17910, #G_stored#17924, #G_stored#17925, #frontier#17793, #frontier_alt#17804, #unvisited_alt#17820, #unvisited_use_dense#17846, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v15 = Finch.Tensor(Finch.SparseHashLevel{Int64}(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(UInt8[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Tuple{Int64,Int64,UInt8}[]), (1, 2)), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Int[0])))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v19 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v23 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_f16cb2188c4e46c490ae9ed760217a1b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v22 .= false
        for v48 = 1:v23
            for v49 = 1:v24
                let v50 = v1[v49,v48]
                    let v51 = v0[v49,v48]
                        if !isequal(Finch.logical_and(v51,isequal(v50,0.0)),false)
                            v22[v49,v48] <<Finch.initwrite(false)>>= Finch.logical_and(v51,isequal(v50,0.0))
                        end
                    end
                end
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v22,v13,v14,v15,v16,v17,v18,v1,v19,v20,v0,v21
    end
end)

# block kernel 35
# arguments: ##unvisited_alt#17820_stored#17859 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#17820_stored#17860 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#17857 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#17858 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#17793_alt#17868 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#17879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17880 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17894 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17895 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17910 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17924 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#17793 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#17804 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#17820 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_est#17861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#17846 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#17793_alt#17868, #G_stored#17879, #G_stored#17880, #G_stored#17894, #G_stored#17895, #G_stored#17909, #G_stored#17910, #G_stored#17924, #G_stored#17925, #frontier#17793, #frontier_alt#17804, #unvisited_alt#17820, #unvisited_use_dense#17846, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_15b22390e69d4bc783f6fe47814b3925

# block kernel 36
# arguments: #unvisited_alt#17820 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#17793_alt#17868 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#17879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17880 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17894 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17895 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17910 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17924 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#17793 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#17804 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #unvisited_nnz_count#17824 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_nnz_count#17824_local#20842 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##frontier#17793_alt#17868, #G_stored#17879, #G_stored#17880, #G_stored#17894, #G_stored#17895, #G_stored#17909, #G_stored#17910, #G_stored#17924, #G_stored#17925, #frontier#17793, #frontier_alt#17804, #unvisited_alt#17820, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, #unvisited_nnz_count#17824
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v14 = Finch.Tensor(Finch.SparseHashLevel{Int64}(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(UInt8[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Tuple{Int64,Int64,UInt8}[]), (1, 2)), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Int[0])))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v18 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v22 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v23 = Finch.Scalar{0, Int64}(0)
        v24 = 1
        v25 = 1
    Finch.@finch_kernel function kernel_144415a23f6747ad86c3b5c330c638f2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25)
        v21 .= false
        v23 .= 0
        for v49 = 1:v24
            for v50 = 1:v25
                let v51 = v1[v50,v49]
                    let v52 = v0[v50,v49]
                        v21[v50,v49] <<Finch.initwrite(false)>>= Finch.logical_and(v52,isequal(v51,0.0))
                        v23[] += !isequal(Finch.logical_and(v52,isequal(v51,0.0)),false)
                    end
                end
            end
        end
        v22 .= 0
        v22[] := v23[]
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v0,v13,v14,v15,v16,v17,v1,v18,v19,v21,v20,v22
    end
end)

# block kernel 37
# arguments: #unvisited_stored#17862 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#17863 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#17864 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#17865 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#17793_alt#17868 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#17879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17880 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17894 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17895 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17910 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17924 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#17793 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#17804 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#17820 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#17846 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#17866 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#17793_alt#17868, #G_stored#17879, #G_stored#17880, #G_stored#17894, #G_stored#17895, #G_stored#17909, #G_stored#17910, #G_stored#17924, #G_stored#17925, #frontier#17793, #frontier_alt#17804, #unvisited_alt#17820, #unvisited_to_sparse#17866, #unvisited_use_dense#17846, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_2ed154c3bda84e829b1d4e871ab804e2

# block kernel 38
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#17793_alt#17868 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#17879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17880 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17894 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17895 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17910 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17924 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#17793 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#17804 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#17846 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#17820 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#17793_alt#17868, #G_stored#17879, #G_stored#17880, #G_stored#17894, #G_stored#17895, #G_stored#17909, #G_stored#17910, #G_stored#17924, #G_stored#17925, #frontier#17793, #frontier_alt#17804, #unvisited_alt#17820, #unvisited_use_dense#17846, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_51ea0c2ac7f14fa6bc65d46b20fd338f

# block kernel 39
# arguments: #unvisited_alt#17820 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#17793_alt#17868 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#17879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17880 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17894 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17895 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17910 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17924 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#17793 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#17804 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#17846 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#17793_alt#17868, #G_stored#17879, #G_stored#17880, #G_stored#17894, #G_stored#17895, #G_stored#17909, #G_stored#17910, #G_stored#17924, #G_stored#17925, #frontier#17793, #frontier_alt#17804, #unvisited_alt#17820, #unvisited_use_dense#17846, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v15 = Finch.Tensor(Finch.SparseHashLevel{Int64}(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(UInt8[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Tuple{Int64,Int64,UInt8}[]), (1, 2)), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Int[0])))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v19 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v23 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_a29ed1d8a56b4088a866e9eca9901f76(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        for v48 = 1:v23
            for v49 = 1:v24
                v0[v49,v48] <<Finch.logical_and>>= isequal(v1[v49,v48],0.0)
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v0,v13,v14,v15,v16,v17,v18,v1,v19,v20,v21,v22
    end
end)

# block kernel 40
# arguments: #unvisited_use_dense#17846 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#17793_alt#17868 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#17879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17880 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17894 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17895 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17910 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17924 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#17793 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#17804 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#17820 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#17823 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#17793_alt#17868, #G_stored#17879, #G_stored#17880, #G_stored#17894, #G_stored#17895, #G_stored#17909, #G_stored#17910, #G_stored#17924, #G_stored#17925, #frontier#17793, #frontier_alt#17804, #unvisited_alt#17820, #unvisited_in_dense#17823, #unvisited_use_dense#17846, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_326353853fe949518cfb8fb03060075e

# block kernel 41
# arguments: #frontier_stored#17906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#17907 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#17908 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17910 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#17911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#17793_alt#17868_size#17904 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#17793_alt#17868_size#17905 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#17793_alt#17868 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#17879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17880 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17894 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17895 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17924 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#17793 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#17804 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#17820 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#17823 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#17793_est#17912 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#17793_use_dense#17903 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#17793_alt#17868, ##frontier#17793_use_dense#17903, #G_stored#17879, #G_stored#17880, #G_stored#17894, #G_stored#17895, #G_stored#17909, #G_stored#17910, #G_stored#17924, #G_stored#17925, #frontier#17793, #frontier_alt#17804, #unvisited_alt#17820, #unvisited_in_dense#17823, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v20 = Finch.Tensor(Finch.SparseHashLevel{Int64}(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(UInt8[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Tuple{Int64,Int64,UInt8}[]), (1, 2)), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Int[0])))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v23 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v25 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v27 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v29 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v30 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
    Finch.@finch_kernel function kernel_5ee163657cb342fea3d028618d1f7525(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
        v29[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1)),(v6[] * v7[]))
        v30[] := (v29[] > (0.04 * (v6[] * v7[])))
        return v8,v30,v9,v10,v11,v12,v3,v4,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28
    end
end)

# block kernel 42
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_stored#17879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17880 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17894 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17895 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17910 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17924 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#17793 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#17804 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#17820 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#17823 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#17793_alt#17868 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#17793_alt#17868_nnz_count#17872 :: FiberTensorFType(ElementLevelFType(fv=0)), ####frontier#17793_alt#17868_nnz_count#17872_local#21237 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##frontier#17793_alt#17868, #G_stored#17879, #G_stored#17880, #G_stored#17894, #G_stored#17895, #G_stored#17909, #G_stored#17910, #G_stored#17924, #G_stored#17925, #frontier#17793, #frontier_alt#17804, #unvisited_alt#17820, #unvisited_in_dense#17823, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#17793_alt#17868_nnz_count#17872
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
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
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v15 = Finch.Tensor(Finch.SparseHashLevel{Int64}(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(UInt8[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Tuple{Int64,Int64,UInt8}[]), (1, 2)), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Int[0])))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v19 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v23 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v24 = Finch.Scalar{0, Int64}(0)
        v25 = 1
        v26 = 1
        v28 = 1
    Finch.@finch_kernel function kernel_c3c95301753c40db84a93cf63dc2f844(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v28)
        v22 .= 0.0
        for v50 = 1:v25
            for v51 = 1:v26
                let v52 = v0[v51,v50]
                    if !isequal(v52,0.0)
                        for v53 = 1:v28
                            v22[v53,v50] += ((v52 * v1[v53,v51]) * v2[v53,v50])
                        end
                    end
                end
            end
        end
        v24 .= 0
        for v54 = 1:v25
            for v55 = 1:v28
                v24[] += !isequal(v22[v55,v54],0.0)
            end
        end
        v23 .= 0
        v23[] := v24[]
        return v22,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v1,v15,v16,v17,v18,v0,v19,v20,v2,v21,v23
    end
end)

# block kernel 43
# arguments: ###frontier#17793_alt#17868_stored#17913 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#17793_alt#17868_stored#17914 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#17793_alt#17868_size#17915 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#17793_alt#17868_size#17916 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#17793_alt#17868 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#17879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17880 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17894 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17895 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17910 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17924 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#17793 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#17804 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#17820 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#17823 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#17793_use_dense#17903 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#17793_to_sparse#17917 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#17793_alt#17868, ##frontier#17793_to_sparse#17917, ##frontier#17793_use_dense#17903, #G_stored#17879, #G_stored#17880, #G_stored#17894, #G_stored#17895, #G_stored#17909, #G_stored#17910, #G_stored#17924, #G_stored#17925, #frontier#17793, #frontier_alt#17804, #unvisited_alt#17820, #unvisited_in_dense#17823, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_d2db28de0edc4b2f9feb7ced412104f2

# block kernel 44
# arguments: ##frontier#17793_alt#17868 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#17793_use_dense#17903 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#17879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17880 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17894 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17895 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17910 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17924 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#17804 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#17820 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#17823 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#17793 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#17793_alt#17868, ##frontier#17793_use_dense#17903, #G_stored#17879, #G_stored#17880, #G_stored#17894, #G_stored#17895, #G_stored#17909, #G_stored#17910, #G_stored#17924, #G_stored#17925, #frontier#17793, #frontier_alt#17804, #unvisited_alt#17820, #unvisited_in_dense#17823, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_b9f94a1719984e0f94d2417c438f02c3

# block kernel 45
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#17793_alt#17868 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#17793_use_dense#17903 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#17879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17880 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17894 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17895 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17910 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17924 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#17804 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#17820 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#17823 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#17793 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#17793_alt#17868, ##frontier#17793_use_dense#17903, #G_stored#17879, #G_stored#17880, #G_stored#17894, #G_stored#17895, #G_stored#17909, #G_stored#17910, #G_stored#17924, #G_stored#17925, #frontier#17793, #frontier_alt#17804, #unvisited_alt#17820, #unvisited_in_dense#17823, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v16 = Finch.Tensor(Finch.SparseHashLevel{Int64}(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(UInt8[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Tuple{Int64,Int64,UInt8}[]), (1, 2)), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Int[0])))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v20 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v24 = 1
        v25 = 1
        v27 = 1
    Finch.@finch_kernel function kernel_bff6fed4b7d0426c9308cd4f1deaf9c0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v27)
        v23 .= 0.0
        for v49 = 1:v24
            for v50 = 1:v25
                let v51 = v0[v50,v49]
                    if !isequal(v51,0.0)
                        for v52 = 1:v27
                            let v53 = v2[v52,v49]
                                let v54 = v1[v52,v50]
                                    if !isequal(((v51 * v54) * v53),0.0)
                                        v23[v52,v49] += ((v51 * v54) * v53)
                                    end
                                end
                            end
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v23,v13,v14,v15,v1,v16,v17,v18,v19,v0,v20,v21,v2,v22
    end
end)

# block kernel 46
# arguments: ##frontier#17793_use_dense#17903 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#17793_alt#17868 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#17879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17880 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17894 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17895 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17910 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17924 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#17793 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#17804 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#17820 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#17823 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#17793_in_dense#17871 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#17793_alt#17868, ##frontier#17793_in_dense#17871, #G_stored#17879, #G_stored#17880, #G_stored#17894, #G_stored#17895, #G_stored#17909, #G_stored#17910, #G_stored#17924, #G_stored#17925, #frontier#17793, #frontier_alt#17804, #unvisited_alt#17820, #unvisited_in_dense#17823, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_562d7533353749e1a31d08299a52f015

# block kernel 47
# arguments: #frontier_stored#17921 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#17820_stored#17922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#17923 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17924 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#17820_stored#17926 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#17793_alt#17868_size#17919 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#17793_alt#17868_size#17920 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#17793_alt#17868 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#17879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17880 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17894 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17895 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17910 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#17793 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#17804 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#17820 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#17823 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#17793_est#17927 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#17793_use_dense#17918 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#17793_alt#17868, ##frontier#17793_use_dense#17918, #G_stored#17879, #G_stored#17880, #G_stored#17894, #G_stored#17895, #G_stored#17909, #G_stored#17910, #G_stored#17924, #G_stored#17925, #frontier#17793, #frontier_alt#17804, #unvisited_alt#17820, #unvisited_in_dense#17823, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v20 = Finch.Tensor(Finch.SparseHashLevel{Int64}(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(UInt8[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Tuple{Int64,Int64,UInt8}[]), (1, 2)), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Int[0])))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v23 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v25 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v27 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v29 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v30 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
    Finch.@finch_kernel function kernel_f4ac0d994c664a929746ff06aad6cae6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
        v29[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1)),(v6[] * v7[]))
        v30[] := (v29[] > (0.04 * (v6[] * v7[])))
        return v8,v30,v9,v10,v11,v12,v13,v14,v3,v4,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28
    end
end)

# block kernel 48
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#17820 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #G_stored#17879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17880 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17894 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17895 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17910 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17924 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#17793 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#17804 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#17823 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#17793_alt#17868 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#17793_alt#17868_nnz_count#17872 :: FiberTensorFType(ElementLevelFType(fv=0)), ####frontier#17793_alt#17868_nnz_count#17872_local#21714 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##frontier#17793_alt#17868, #G_stored#17879, #G_stored#17880, #G_stored#17894, #G_stored#17895, #G_stored#17909, #G_stored#17910, #G_stored#17924, #G_stored#17925, #frontier#17793, #frontier_alt#17804, #unvisited_alt#17820, #unvisited_in_dense#17823, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#17793_alt#17868_nnz_count#17872
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v14 = Finch.Tensor(Finch.SparseHashLevel{Int64}(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(UInt8[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Tuple{Int64,Int64,UInt8}[]), (1, 2)), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Int[0])))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v18 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v23 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v24 = Finch.Scalar{0, Int64}(0)
        v25 = 1
        v26 = 1
        v28 = 1
    Finch.@finch_kernel function kernel_ab480f6bfaf04329b0c4989585bc6fa1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v28)
        v22 .= 0.0
        for v50 = 1:v25
            for v51 = 1:v26
                let v52 = v0[v51,v50]
                    if !isequal(v52,0.0)
                        for v53 = 1:v28
                            v22[v53,v50] += ((v52 * v1[v53,v51]) * v2[Finch.follow(v53),v50])
                        end
                    end
                end
            end
        end
        v24 .= 0
        for v54 = 1:v25
            for v55 = 1:v28
                v24[] += !isequal(v22[v55,v54],0.0)
            end
        end
        v23 .= 0
        v23[] := v24[]
        return v22,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v2,v13,v1,v14,v15,v16,v17,v0,v18,v19,v20,v21,v23
    end
end)

# block kernel 49
# arguments: ###frontier#17793_alt#17868_stored#17928 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#17793_alt#17868_stored#17929 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#17793_alt#17868_size#17930 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#17793_alt#17868_size#17931 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#17793_alt#17868 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#17879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17880 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17894 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17895 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17910 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17924 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#17793 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#17804 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#17820 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#17823 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#17793_use_dense#17918 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#17793_to_sparse#17932 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#17793_alt#17868, ##frontier#17793_to_sparse#17932, ##frontier#17793_use_dense#17918, #G_stored#17879, #G_stored#17880, #G_stored#17894, #G_stored#17895, #G_stored#17909, #G_stored#17910, #G_stored#17924, #G_stored#17925, #frontier#17793, #frontier_alt#17804, #unvisited_alt#17820, #unvisited_in_dense#17823, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_d2db28de0edc4b2f9feb7ced412104f2

# block kernel 50
# arguments: ##frontier#17793_alt#17868 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#17793_use_dense#17918 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#17879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17880 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17894 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17895 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17910 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17924 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#17804 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#17820 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#17823 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#17793 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#17793_alt#17868, ##frontier#17793_use_dense#17918, #G_stored#17879, #G_stored#17880, #G_stored#17894, #G_stored#17895, #G_stored#17909, #G_stored#17910, #G_stored#17924, #G_stored#17925, #frontier#17793, #frontier_alt#17804, #unvisited_alt#17820, #unvisited_in_dense#17823, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_b9f94a1719984e0f94d2417c438f02c3

# block kernel 51
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#17820 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#17793_alt#17868 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#17793_use_dense#17918 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#17879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17880 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17894 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17895 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17910 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17924 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#17804 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#17823 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#17793 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#17793_alt#17868, ##frontier#17793_use_dense#17918, #G_stored#17879, #G_stored#17880, #G_stored#17894, #G_stored#17895, #G_stored#17909, #G_stored#17910, #G_stored#17924, #G_stored#17925, #frontier#17793, #frontier_alt#17804, #unvisited_alt#17820, #unvisited_in_dense#17823, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v15 = Finch.Tensor(Finch.SparseHashLevel{Int64}(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(UInt8[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Tuple{Int64,Int64,UInt8}[]), (1, 2)), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Int[0])))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v19 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v24 = 1
        v25 = 1
        v27 = 1
    Finch.@finch_kernel function kernel_03a96338442f46dd87086ddac5cb965f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v27)
        v23 .= 0.0
        for v49 = 1:v24
            for v50 = 1:v25
                let v51 = v0[v50,v49]
                    if !isequal(v51,0.0)
                        for v52 = 1:v27
                            let v53 = v2[Finch.follow(v52),v49]
                                let v54 = v1[v52,v50]
                                    if !isequal(((v51 * v54) * v53),0.0)
                                        v23[v52,v49] += ((v51 * v54) * v53)
                                    end
                                end
                            end
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v23,v13,v2,v14,v1,v15,v16,v17,v18,v0,v19,v20,v21,v22
    end
end)

# block kernel 52
# arguments: ##frontier#17793_use_dense#17918 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#17793_alt#17868 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#17879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17880 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17894 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17895 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17910 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17924 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#17793 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#17804 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#17820 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#17823 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#17793_in_dense#17871 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#17793_alt#17868, ##frontier#17793_in_dense#17871, #G_stored#17879, #G_stored#17880, #G_stored#17894, #G_stored#17895, #G_stored#17909, #G_stored#17910, #G_stored#17924, #G_stored#17925, #frontier#17793, #frontier_alt#17804, #unvisited_alt#17820, #unvisited_in_dense#17823, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_562d7533353749e1a31d08299a52f015

# block kernel 53
# arguments: ##frontier#17793_stored#17812 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#17793_stored#17813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#17804_size#17810 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#17804_size#17811 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#17793_alt#17868 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#17793_in_dense#17871 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#17879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17880 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17894 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17895 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17910 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17924 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#17793 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#17804 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#17820 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#17823 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_est#17814 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#17809 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#17793_alt#17868, ##frontier#17793_in_dense#17871, #G_stored#17879, #G_stored#17880, #G_stored#17894, #G_stored#17895, #G_stored#17909, #G_stored#17910, #G_stored#17924, #G_stored#17925, #frontier#17793, #frontier_alt#17804, #frontier_use_dense#17809, #unvisited_alt#17820, #unvisited_in_dense#17823, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v19 = Finch.Tensor(Finch.SparseHashLevel{Int64}(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(UInt8[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Tuple{Int64,Int64,UInt8}[]), (1, 2)), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Int[0])))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v22 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v24 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v27 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v28 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v29 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
    Finch.@finch_kernel function kernel_c212303b51fd4e10966d7eacb7217123(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29)
        v28[] := min((max(v0[],1) * max(v1[],1)),(v2[] * v3[]))
        v29[] := (v28[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v29,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27
    end
end)

# block kernel 54
# arguments: ##frontier#17793_alt#17868 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#17793_in_dense#17871 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#17879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17880 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17894 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17895 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17910 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17924 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#17793 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#17820 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#17823 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#17804 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier_alt#17804_nnz_count#17808 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier_alt#17804_nnz_count#17808_local#22265 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##frontier#17793_alt#17868, ##frontier#17793_in_dense#17871, #G_stored#17879, #G_stored#17880, #G_stored#17894, #G_stored#17895, #G_stored#17909, #G_stored#17910, #G_stored#17924, #G_stored#17925, #frontier#17793, #frontier_alt#17804, #unvisited_alt#17820, #unvisited_in_dense#17823, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ##frontier_alt#17804_nnz_count#17808
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v14 = Finch.Tensor(Finch.SparseHashLevel{Int64}(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(UInt8[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Tuple{Int64,Int64,UInt8}[]), (1, 2)), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Int[0])))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v24 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v25 = Finch.Scalar{0, Int64}(0)
        v26 = 1
        v27 = 1
    Finch.@finch_kernel function kernel_e8ee12337e0e43e9b9a010ac4be393c8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
        v23 .= 0.0
        v25 .= 0
        for v51 = 1:v26
            for v52 = 1:v27
                let v53 = v0[v52,v51]
                    v23[v52,v51] <<Finch.initwrite(0.0)>>= v53
                    v25[] += !isequal(v53,0.0)
                end
            end
        end
        v24 .= 0
        v24[] := v25[]
        return v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v23,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v24
    end
end)

# block kernel 55
# arguments: ##frontier_alt#17804_stored#17815 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#17804_stored#17816 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#17804_size#17817 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#17804_size#17818 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#17793_alt#17868 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#17793_in_dense#17871 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#17879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17880 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17894 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17895 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17910 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17924 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#17793 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#17804 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#17820 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#17823 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#17809 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#17819 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#17793_alt#17868, ##frontier#17793_in_dense#17871, #G_stored#17879, #G_stored#17880, #G_stored#17894, #G_stored#17895, #G_stored#17909, #G_stored#17910, #G_stored#17924, #G_stored#17925, #frontier#17793, #frontier_alt#17804, #frontier_to_sparse#17819, #frontier_use_dense#17809, #unvisited_alt#17820, #unvisited_in_dense#17823, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v19 = Finch.Tensor(Finch.SparseHashLevel{Int64}(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(UInt8[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Tuple{Int64,Int64,UInt8}[]), (1, 2)), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Int[0])))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v22 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v24 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v27 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v28 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v29 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
    Finch.@finch_kernel function kernel_47f7d19e19224d748cdb937214be4c14(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29)
        v28[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v29 .= false
        v29[] <<Finch.initwrite(false)>>= iszero(v28[])
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v29,v28,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27
    end
end)

# block kernel 56
# arguments: ##frontier#17793_alt#17868 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#17793_in_dense#17871 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#17879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17880 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17894 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17895 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17910 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17924 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#17793 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#17804 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#17809 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#17820 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#17823 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#17793_alt#17868, ##frontier#17793_in_dense#17871, #G_stored#17879, #G_stored#17880, #G_stored#17894, #G_stored#17895, #G_stored#17909, #G_stored#17910, #G_stored#17924, #G_stored#17925, #frontier#17793, #frontier_alt#17804, #frontier_use_dense#17809, #unvisited_alt#17820, #unvisited_in_dense#17823, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v16 = Finch.Tensor(Finch.SparseHashLevel{Int64}(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(UInt8[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Tuple{Int64,Int64,UInt8}[]), (1, 2)), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Int[0])))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v20 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v25 = 1
        v26 = 1
    Finch.@finch_kernel function kernel_5aacf3d87e514d91bbae4ffe84072ea6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26)
        v24 .= 0.0
        for v50 = 1:v25
            for v51 = 1:v26
                let v52 = v0[v51,v50]
                    if !isequal(v52,0.0)
                        v24[v51,v50] <<Finch.initwrite(0.0)>>= v52
                    end
                end
            end
        end
        return v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v24,v20,v21,v22,v23
    end
end)

# block kernel 57
# arguments: ##frontier#17793_alt#17868 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#17793_in_dense#17871 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#17879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17880 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17894 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17895 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17910 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17924 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#17793 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#17804 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#17809 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#17820 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#17823 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#17793_alt#17868, ##frontier#17793_in_dense#17871, #G_stored#17879, #G_stored#17880, #G_stored#17894, #G_stored#17895, #G_stored#17909, #G_stored#17910, #G_stored#17924, #G_stored#17925, #frontier#17793, #frontier_alt#17804, #frontier_use_dense#17809, #unvisited_alt#17820, #unvisited_in_dense#17823, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_5aacf3d87e514d91bbae4ffe84072ea6

# block kernel 58
# arguments: ##frontier#17793_stored#17812 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#17793_stored#17813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#17804_size#17810 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#17804_size#17811 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#17793_alt#17868 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#17793_in_dense#17871 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#17879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17880 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17894 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17895 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17910 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17924 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#17793 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#17804 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#17820 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#17823 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_est#17814 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#17809 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#17793_alt#17868, ##frontier#17793_in_dense#17871, #G_stored#17879, #G_stored#17880, #G_stored#17894, #G_stored#17895, #G_stored#17909, #G_stored#17910, #G_stored#17924, #G_stored#17925, #frontier#17793, #frontier_alt#17804, #frontier_use_dense#17809, #unvisited_alt#17820, #unvisited_in_dense#17823, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_c212303b51fd4e10966d7eacb7217123

# block kernel 59
# arguments: #frontier#17793 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#17793_alt#17868 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#17793_in_dense#17871 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#17879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17880 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17894 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17895 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17910 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17924 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_alt#17820 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#17823 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#17804 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier_alt#17804_nnz_count#17808 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier_alt#17804_nnz_count#17808_local#22669 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##frontier#17793_alt#17868, ##frontier#17793_in_dense#17871, #G_stored#17879, #G_stored#17880, #G_stored#17894, #G_stored#17895, #G_stored#17909, #G_stored#17910, #G_stored#17924, #G_stored#17925, #frontier#17793, #frontier_alt#17804, #unvisited_alt#17820, #unvisited_in_dense#17823, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ##frontier_alt#17804_nnz_count#17808
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v14 = Finch.Tensor(Finch.SparseHashLevel{Int64}(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(UInt8[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Tuple{Int64,Int64,UInt8}[]), (1, 2)), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Int[0])))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v24 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v25 = Finch.Scalar{0, Int64}(0)
        v26 = 1
        v27 = 1
    Finch.@finch_kernel function kernel_751cd8174cdd4bf2bb283ccf74f45bbd(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
        v23 .= 0.0
        v25 .= 0
        for v51 = 1:v26
            for v52 = 1:v27
                let v53 = v0[v52,v51]
                    v23[v52,v51] <<Finch.initwrite(0.0)>>= v53
                    v25[] += !isequal(v53,0.0)
                end
            end
        end
        v24 .= 0
        v24[] := v25[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v0,v23,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v24
    end
end)

# block kernel 60
# arguments: ##frontier_alt#17804_stored#17815 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#17804_stored#17816 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#17804_size#17817 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#17804_size#17818 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#17793_alt#17868 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#17793_in_dense#17871 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#17879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17880 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17894 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17895 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17910 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17924 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#17793 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#17804 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#17820 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#17823 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#17809 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#17819 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#17793_alt#17868, ##frontier#17793_in_dense#17871, #G_stored#17879, #G_stored#17880, #G_stored#17894, #G_stored#17895, #G_stored#17909, #G_stored#17910, #G_stored#17924, #G_stored#17925, #frontier#17793, #frontier_alt#17804, #frontier_to_sparse#17819, #frontier_use_dense#17809, #unvisited_alt#17820, #unvisited_in_dense#17823, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_47f7d19e19224d748cdb937214be4c14

# block kernel 61
# arguments: #frontier_alt#17804 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#17793_alt#17868 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#17793_in_dense#17871 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#17879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17880 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17894 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17895 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17910 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17924 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#17793 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#17809 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#17820 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#17823 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#17793_alt#17868, ##frontier#17793_in_dense#17871, #G_stored#17879, #G_stored#17880, #G_stored#17894, #G_stored#17895, #G_stored#17909, #G_stored#17910, #G_stored#17924, #G_stored#17925, #frontier#17793, #frontier_alt#17804, #frontier_use_dense#17809, #unvisited_alt#17820, #unvisited_in_dense#17823, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v16 = Finch.Tensor(Finch.SparseHashLevel{Int64}(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(UInt8[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Tuple{Int64,Int64,UInt8}[]), (1, 2)), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Int[0])))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v20 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v25 = 1
        v26 = 1
    Finch.@finch_kernel function kernel_27bc93a61f1c4d728b2328d89e6a0aab(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26)
        v24 .= 0.0
        for v50 = 1:v25
            for v51 = 1:v26
                let v52 = v0[v51,v50]
                    if !isequal(v52,0.0)
                        v24[v51,v50] <<Finch.initwrite(0.0)>>= v52
                    end
                end
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v0,v12,v13,v14,v15,v16,v17,v18,v19,v24,v20,v21,v22,v23
    end
end)

# block kernel 62
# arguments: #frontier#17793 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#17793_alt#17868 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#17793_in_dense#17871 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#17879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17880 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17894 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17895 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17910 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17924 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#17804 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#17809 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#17820 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#17823 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#17793_alt#17868, ##frontier#17793_in_dense#17871, #G_stored#17879, #G_stored#17880, #G_stored#17894, #G_stored#17895, #G_stored#17909, #G_stored#17910, #G_stored#17924, #G_stored#17925, #frontier#17793, #frontier_alt#17804, #frontier_use_dense#17809, #unvisited_alt#17820, #unvisited_in_dense#17823, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v16 = Finch.Tensor(Finch.SparseHashLevel{Int64}(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(UInt8[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Tuple{Int64,Int64,UInt8}[]), (1, 2)), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Int[0])))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v20 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v25 = 1
        v26 = 1
    Finch.@finch_kernel function kernel_aa316cdef4684477adb94001e8dd0a66(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26)
        v24 .= 0.0
        for v50 = 1:v25
            for v51 = 1:v26
                let v52 = v0[v51,v50]
                    if !isequal(v52,0.0)
                        v24[v51,v50] <<Finch.initwrite(0.0)>>= v52
                    end
                end
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v0,v11,v12,v13,v14,v15,v16,v17,v18,v19,v24,v20,v21,v22,v23
    end
end)

# block kernel 63
# arguments: #frontier_use_dense#17809 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#17793_alt#17868 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#17793_in_dense#17871 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#17879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17880 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17894 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17895 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17910 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17924 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#17793 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#17804 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#17820 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#17823 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#17807 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#17793_alt#17868, ##frontier#17793_in_dense#17871, #G_stored#17879, #G_stored#17880, #G_stored#17894, #G_stored#17895, #G_stored#17909, #G_stored#17910, #G_stored#17924, #G_stored#17925, #frontier#17793, #frontier_alt#17804, #frontier_in_dense#17807, #frontier_use_dense#17809, #unvisited_alt#17820, #unvisited_in_dense#17823, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v16 = Finch.Tensor(Finch.SparseHashLevel{Int64}(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(UInt8[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Tuple{Int64,Int64,UInt8}[]), (1, 2)), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Int[0])))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v25 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
    Finch.@finch_kernel function kernel_48ff57c8e11b4dc79c47c3978cdf5dae(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25)
        v25 .= false
        v25[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v25,v0,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24
    end
end)

# block kernel 64
# arguments: #frontier_alt#17804 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#17793_alt#17868 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#17793_in_dense#17871 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#17879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17880 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17894 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17895 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17910 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17924 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#17793 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#17807 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#17820 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#17823 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #nonempty_local#22990 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#17793_alt#17868, ##frontier#17793_in_dense#17871, #G_stored#17879, #G_stored#17880, #G_stored#17894, #G_stored#17895, #G_stored#17909, #G_stored#17910, #G_stored#17924, #G_stored#17925, #frontier#17793, #frontier_alt#17804, #frontier_in_dense#17807, #unvisited_alt#17820, #unvisited_in_dense#17823, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v16 = Finch.Tensor(Finch.SparseHashLevel{Int64}(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(UInt8[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Tuple{Int64,Int64,UInt8}[]), (1, 2)), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Int[0])))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v25 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v26 = Finch.Scalar{false, Bool}(false)
        v27 = 1
        v28 = 1
    Finch.@finch_kernel function kernel_b5683bef5596400ba9ed139e72f4a8c0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28)
        v26 .= false
        for v52 = 1:v27
            for v53 = 1:v28
                v26[] <<Finch.logical_or>>= (v0[v53,v52] > 0.0)
            end
        end
        v25 .= false
        v25[] := v26[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v0,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v25,v22,v23,v24
    end
end)

# block kernel 65
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#17793_alt#17868 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#17793_in_dense#17871 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#17879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17880 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17894 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17895 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17910 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17924 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#17793 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#17804 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#17807 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#17820 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#17823 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #nonempty_local#23072 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#17793_alt#17868, ##frontier#17793_in_dense#17871, #G_stored#17879, #G_stored#17880, #G_stored#17894, #G_stored#17895, #G_stored#17909, #G_stored#17910, #G_stored#17924, #G_stored#17925, #frontier#17793, #frontier_alt#17804, #frontier_in_dense#17807, #unvisited_alt#17820, #unvisited_in_dense#17823, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v17 = Finch.Tensor(Finch.SparseHashLevel{Int64}(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(UInt8[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Tuple{Int64,Int64,UInt8}[]), (1, 2)), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Int[0])))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v21 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v25 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v26 = Finch.Scalar{false, Bool}(false)
        v27 = 1
        v28 = 1
    Finch.@finch_kernel function kernel_4400a475ba9f446cbd02809550aa8dd6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28)
        v26 .= false
        for v52 = 1:v27
            for v53 = 1:v28
                v26[] <<Finch.logical_or>>= (v0[v53,v52] > 0.0)
            end
        end
        v25 .= false
        v25[] := v26[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v0,v21,v25,v22,v23,v24
    end
end)

# block kernel 66
# arguments: #unvisited_in_dense#17823 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#17793_in_dense#17871 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_alt#17867 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#17793_in_dense#17871, #unvisited_in_alt#17867, G, H, W, bc_update, d, nS0, paths, upd
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v1 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v3 = Finch.Tensor(Finch.SparseHashLevel{Int64}(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(UInt8[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Tuple{Int64,Int64,UInt8}[]), (1, 2)), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Int[0])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
    Finch.@finch_kernel function kernel_1a072d96e17b44faa2eac48b6511a383(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10 .= false
        v10[] <<Finch.initwrite(false)>>= iszero(v0[])
        return v1,v10,v2,v3,v4,v5,v6,v7,v8,v9
    end
end)

# block kernel 67
# arguments: bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #condition#17801 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#17801, G, H, W, bc_update, d, nS0, paths, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v3 = Finch.Tensor(Finch.SparseHashLevel{Int64}(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(UInt8[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Tuple{Int64,Int64,UInt8}[]), (1, 2)), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Int[0])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v9 = 1
        v10 = 1
    Finch.@finch_kernel function kernel_e05cd95acb734a9c9715f43b8d176f0d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        for v22 = 1:v9
            for v23 = 1:v10
                v0[v23,v22] := 1.0
            end
        end
        v8 .= false
        v8[] <<Finch.initwrite(false)>>= (v1[] > 2)
        return v8,v2,v3,v4,v0,v1,v5,v6,v7
    end
end)

# block kernel 68
# arguments: #W_alt#17933 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #condition#17801 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#17936 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#17933, #W_in_dense#17936, #condition#17801, G, H, W, bc_update, d, nS0, paths, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v3 = Finch.Tensor(Finch.SparseHashLevel{Int64}(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(UInt8[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Tuple{Int64,Int64,UInt8}[]), (1, 2)), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Int[0])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
    Finch.@finch_kernel function kernel_07ebf85060d04f34ac805c6a34d9917e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10[] := false
        return v0,v10,v1,v2,v3,v4,v5,v6,v7,v8,v9
    end
end)

# block kernel 69
# arguments: #W_alt#17933 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#17936 :: FiberTensorFType(ElementLevelFType(fv=False)), #condition#17801 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#17949 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#17952 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#17933, #W_in_dense#17936, #condition#17801, #upd_alt#17949, #upd_in_dense#17952, G, H, W, bc_update, d, nS0, paths, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v2 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v5 = Finch.Tensor(Finch.SparseHashLevel{Int64}(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(UInt8[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Tuple{Int64,Int64,UInt8}[]), (1, 2)), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Int[0])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
    Finch.@finch_kernel function kernel_5f9b0e906516405c9a2eca11e69cdb30(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12[] := false
        return v0,v1,v2,v3,v12,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 70
# arguments: d :: FiberTensorFType(ElementLevelFType(fv=0)), #H_slice#17787 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), #H_size#17788 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#17789 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#17933 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#17949 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #init_arg#17802 :: FiberTensorFType(ElementLevelFType(fv=0)), ##init_arg#17802_local#23272 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #H_size#17788, #H_size#17789, #H_slice#17787, #W_alt#17933, #upd_alt#17949, G, H, W, bc_update, d, nS0, paths, upd
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v2 = Finch.Tensor(Finch.SparseHashLevel{Int64}(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(UInt8[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Tuple{Int64,Int64,UInt8}[]), (1, 2)), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Int[0])))
        v3 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v14 = Finch.Scalar{0, Int64}(0)
        v18 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_2ef8269ce4d9442993c965c87cffef50(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v18,v19)
        v14 .= 0
        v14[] := v13[]
        v14[] := (v0[] - 1)
        v1 .= false
        for v34 = 1:v18
            for v35 = 1:v19
                let v36 = v2[v35,v34,identity(v14[] + 1)]
                    if !isequal(v36,false)
                        v1[v35,v34] <<Finch.initwrite(false)>>= v36
                    end
                end
            end
        end
        return v3,v4,v1,v5,v6,v7,v2,v8,v9,v0,v10,v11,v12
    end
end)

# block kernel 71
# arguments: ##H_slice#17787_stored#17941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##H_slice#17787_stored#17942 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##W_alt#17933_size#17939 :: FiberTensorFType(ElementLevelFType(fv=0)), ##W_alt#17933_size#17940 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#17788 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#17789 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_slice#17787 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#17933 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#17949 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_est#17943 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #W_use_dense#17938 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #H_size#17788, #H_size#17789, #H_slice#17787, #W_alt#17933, #W_use_dense#17938, #upd_alt#17949, G, H, W, bc_update, d, nS0, paths, upd
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v10 = Finch.Tensor(Finch.SparseHashLevel{Int64}(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(UInt8[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Tuple{Int64,Int64,UInt8}[]), (1, 2)), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Int[0])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v14 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v18 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
    Finch.@finch_kernel function kernel_bb2096c5875449d2884265cfd11efd72(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17[] := min((v0[] * v1[]),(v2[] * v3[]))
        v18[] := (v17[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v6,v7,v18,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 72
# arguments: #H_slice#17787 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #H_size#17788 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#17789 :: FiberTensorFType(ElementLevelFType(fv=0)), #upd_alt#17949 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#17933 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##W_alt#17933_nnz_count#17937 :: FiberTensorFType(ElementLevelFType(fv=0)), ###W_alt#17933_nnz_count#17937_local#23381 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #H_size#17788, #H_size#17789, #W_alt#17933, #upd_alt#17949, G, H, W, bc_update, d, nS0, paths, upd, ##W_alt#17933_nnz_count#17937
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v7 = Finch.Tensor(Finch.SparseHashLevel{Int64}(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(UInt8[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Tuple{Int64,Int64,UInt8}[]), (1, 2)), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Int[0])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_2a4ed684ab03410fa9dbe7b0122594f5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v12 .= 0.0
        v14 .= 0
        for v34 = 1:v15
            for v35 = 1:v16
                let v36 = v2[v35,v34]
                    let v37 = v1[v35,v34]
                        let v38 = v0[v35,v34]
                            v12[v35,v34] <<Finch.initwrite(0.0)>>= ifelse(v38,(v37 / v36),0.0)
                            v14[] += !isequal(ifelse(v38,(v37 / v36),0.0),0.0)
                        end
                    end
                end
            end
        end
        v13 .= 0
        v13[] := v14[]
        return v3,v4,v12,v5,v6,v7,v8,v1,v9,v10,v2,v11,v13
    end
end)

# block kernel 73
# arguments: ##W_alt#17933_stored#17944 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##W_alt#17933_stored#17945 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##W_alt#17933_size#17946 :: FiberTensorFType(ElementLevelFType(fv=0)), ##W_alt#17933_size#17947 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#17788 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#17789 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#17933 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#17949 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_use_dense#17938 :: FiberTensorFType(ElementLevelFType(fv=False)), #W_to_sparse#17948 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #H_size#17788, #H_size#17789, #W_alt#17933, #W_to_sparse#17948, #W_use_dense#17938, #upd_alt#17949, G, H, W, bc_update, d, nS0, paths, upd
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v9 = Finch.Tensor(Finch.SparseHashLevel{Int64}(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(UInt8[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Tuple{Int64,Int64,UInt8}[]), (1, 2)), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Int[0])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v13 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v17 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
    Finch.@finch_kernel function kernel_50c113e4ac3c49ce9f3e0c0d861f7798(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= iszero(v16[])
        return v4,v5,v6,v17,v16,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 74
# arguments: #W_alt#17933 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #H_size#17788 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#17789 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_use_dense#17938 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#17949 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #H_size#17788, #H_size#17789, #W_alt#17933, #W_use_dense#17938, #upd_alt#17949, G, H, W, bc_update, d, nS0, paths, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v6 = Finch.Tensor(Finch.SparseHashLevel{Int64}(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(UInt8[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Tuple{Int64,Int64,UInt8}[]), (1, 2)), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Int[0])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v13 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_e9032885b7c3406e93a9fbbe9d98fdb0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v12 .= 0.0
        for v30 = 1:v13
            for v31 = 1:v14
                let v32 = v0[v31,v30]
                    if !isequal(v32,0.0)
                        v12[v31,v30] <<Finch.initwrite(0.0)>>= v32
                    end
                end
            end
        end
        return v1,v2,v0,v3,v4,v5,v6,v12,v7,v8,v9,v10,v11
    end
end)

# block kernel 75
# arguments: #H_slice#17787 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #H_size#17788 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#17789 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#17933 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_use_dense#17938 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#17949 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #H_size#17788, #H_size#17789, #W_alt#17933, #W_use_dense#17938, #upd_alt#17949, G, H, W, bc_update, d, nS0, paths, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v9 = Finch.Tensor(Finch.SparseHashLevel{Int64}(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(UInt8[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Tuple{Int64,Int64,UInt8}[]), (1, 2)), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Int[0])))
        v10 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v14 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_00f0d2c275b242e7bc86e3918c4ddfb5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v13 .= 0.0
        for v33 = 1:v14
            for v34 = 1:v15
                let v35 = v2[v34,v33]
                    let v36 = v1[v34,v33]
                        let v37 = v0[v34,v33]
                            if !isequal(ifelse(v37,(v36 / v35),0.0),0.0)
                                v13[v34,v33] <<Finch.initwrite(0.0)>>= ifelse(v37,(v36 / v35),0.0)
                            end
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v13,v1,v10,v11,v2,v12
    end
end)

# block kernel 76
# arguments: #W_use_dense#17938 :: FiberTensorFType(ElementLevelFType(fv=False)), #H_size#17788 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#17789 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#17933 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#17949 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#17936 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #H_size#17788, #H_size#17789, #W_alt#17933, #W_in_dense#17936, #W_use_dense#17938, #upd_alt#17949, G, H, W, bc_update, d, nS0, paths, upd
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v6 = Finch.Tensor(Finch.SparseHashLevel{Int64}(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(UInt8[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Tuple{Int64,Int64,UInt8}[]), (1, 2)), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Int[0])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
    Finch.@finch_kernel function kernel_263e06ec2b7942e78bf596a88edd7196(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v13,v0,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 77
# arguments: d :: FiberTensorFType(ElementLevelFType(fv=0)), #H_slice#17790 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), #W_alt#17933 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#17936 :: FiberTensorFType(ElementLevelFType(fv=False)), #W_use_dense#17938 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#17949 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #init_arg#17803 :: FiberTensorFType(ElementLevelFType(fv=0)), ##init_arg#17803_local#23625 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #H_slice#17790, #W_alt#17933, #W_in_dense#17936, #W_use_dense#17938, #upd_alt#17949, G, H, W, bc_update, d, nS0, paths, upd
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v2 = Finch.Tensor(Finch.SparseHashLevel{Int64}(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(UInt8[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Tuple{Int64,Int64,UInt8}[]), (1, 2)), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Int[0])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v14 = Finch.Scalar{0, Int64}(0)
        v18 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_524e1e5d2a4e42ba9309847aea196d16(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v18,v19)
        v14 .= 0
        v14[] := v13[]
        v14[] := (v0[] - 2)
        v1 .= false
        for v34 = 1:v18
            for v35 = 1:v19
                let v36 = v2[v35,v34,identity(v14[] + 1)]
                    if !isequal(v36,false)
                        v1[v35,v34] <<Finch.initwrite(false)>>= v36
                    end
                end
            end
        end
        return v1,v3,v4,v5,v6,v7,v2,v8,v9,v0,v10,v11,v12
    end
end)

# block kernel 78
# arguments: ##H_slice#17790_stored#17957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##H_slice#17790_stored#17958 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#17949_size#17955 :: FiberTensorFType(ElementLevelFType(fv=0)), ##upd_alt#17949_size#17956 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_slice#17790 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#17933 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#17936 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#17949 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_est#17959 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #upd_use_dense#17954 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #H_slice#17790, #W_alt#17933, #W_in_dense#17936, #upd_alt#17949, #upd_use_dense#17954, G, H, W, bc_update, d, nS0, paths, upd
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v9 = Finch.Tensor(Finch.SparseHashLevel{Int64}(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(UInt8[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Tuple{Int64,Int64,UInt8}[]), (1, 2)), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Int[0])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v13 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v17 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
    Finch.@finch_kernel function kernel_0df9039b155b4b86b3d0ffe8abb8bb8a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16[] := min((v0[] * v1[]),(v2[] * v3[]))
        v17[] := (v16[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v6,v7,v17,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 79
# arguments: #H_slice#17790 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#17933 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#17936 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#17949 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##upd_alt#17949_nnz_count#17953 :: FiberTensorFType(ElementLevelFType(fv=0)), ###upd_alt#17949_nnz_count#17953_local#23733 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #W_alt#17933, #W_in_dense#17936, #upd_alt#17949, G, H, W, bc_update, d, nS0, paths, upd, ##upd_alt#17949_nnz_count#17953
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v4 = Finch.Tensor(Finch.SparseHashLevel{Int64}(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(UInt8[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Tuple{Int64,Int64,UInt8}[]), (1, 2)), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Int[0])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = 1
        v15 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_1ea959fb94e043549a022174e3c7c0d9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17)
        v11 .= 0.0
        for v33 = 1:v14
            for v34 = 1:v15
                let v35 = v0[v34,v33]
                    if !isequal(v35,false)
                        for v36 = 1:v17
                            v11[v34,v33] += ifelse(v35,(v1[v36,v34] * v2[v36,v33]),0.0)
                        end
                    end
                end
            end
        end
        v13 .= 0
        for v37 = 1:v14
            for v38 = 1:v15
                v13[] += !isequal(v11[v38,v37],0.0)
            end
        end
        v12 .= 0
        v12[] := v13[]
        return v2,v3,v11,v1,v4,v5,v6,v7,v8,v9,v10,v12
    end
end)

# block kernel 80
# arguments: ##upd_alt#17949_stored#17960 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#17949_stored#17961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#17949_size#17962 :: FiberTensorFType(ElementLevelFType(fv=0)), ##upd_alt#17949_size#17963 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#17933 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#17936 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#17949 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_use_dense#17954 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_to_sparse#17964 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#17933, #W_in_dense#17936, #upd_alt#17949, #upd_to_sparse#17964, #upd_use_dense#17954, G, H, W, bc_update, d, nS0, paths, upd
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v8 = Finch.Tensor(Finch.SparseHashLevel{Int64}(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(UInt8[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Tuple{Int64,Int64,UInt8}[]), (1, 2)), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Int[0])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v16 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
    Finch.@finch_kernel function kernel_8bf89fa6056e452c8a22f561df5fcda5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= iszero(v15[])
        return v4,v5,v6,v16,v15,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 81
# arguments: #upd_alt#17949 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#17933 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#17936 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_use_dense#17954 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#17933, #W_in_dense#17936, #upd_alt#17949, #upd_use_dense#17954, G, H, W, bc_update, d, nS0, paths, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v3 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v5 = Finch.Tensor(Finch.SparseHashLevel{Int64}(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(UInt8[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Tuple{Int64,Int64,UInt8}[]), (1, 2)), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Int[0])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_9341fe96c2ec4d80bb0fa646b43be694(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v11 .= 0.0
        for v29 = 1:v12
            for v30 = 1:v13
                let v31 = v0[v30,v29]
                    if !isequal(v31,0.0)
                        v11[v30,v29] <<Finch.initwrite(0.0)>>= v31
                    end
                end
            end
        end
        return v1,v2,v0,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 82
# arguments: #H_slice#17790 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#17933 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#17936 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#17949 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_use_dense#17954 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#17933, #W_in_dense#17936, #upd_alt#17949, #upd_use_dense#17954, G, H, W, bc_update, d, nS0, paths, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v6 = Finch.Tensor(Finch.SparseHashLevel{Int64}(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(UInt8[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Tuple{Int64,Int64,UInt8}[]), (1, 2)), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Int[0])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v13 = 1
        v14 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_9659ee09a90e483eb212e9f99fac8625(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16)
        v12 .= 0.0
        for v32 = 1:v13
            for v33 = 1:v14
                let v34 = v0[v33,v32]
                    if !isequal(v34,false)
                        for v35 = 1:v16
                            let v36 = v2[v35,v32]
                                let v37 = v1[v35,v33]
                                    if !isequal(ifelse(v34,(v37 * v36),0.0),0.0)
                                        v12[v33,v32] += ifelse(v34,(v37 * v36),0.0)
                                    end
                                end
                            end
                        end
                    end
                end
            end
        end
        return v2,v3,v4,v5,v1,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 83
# arguments: #upd_use_dense#17954 :: FiberTensorFType(ElementLevelFType(fv=False)), #W_alt#17933 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#17936 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#17949 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#17952 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#17933, #W_in_dense#17936, #upd_alt#17949, #upd_in_dense#17952, G, H, W, bc_update, d, nS0, paths, upd
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v5 = Finch.Tensor(Finch.SparseHashLevel{Int64}(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(UInt8[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Tuple{Int64,Int64,UInt8}[]), (1, 2)), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Int[0])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
    Finch.@finch_kernel function kernel_093d9495edc243b187b1a58909f35a52(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v12,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 84
# arguments: ##H_slice#17790_stored#17968 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##H_slice#17790_stored#17969 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#17949_size#17966 :: FiberTensorFType(ElementLevelFType(fv=0)), ##upd_alt#17949_size#17967 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_slice#17790 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#17933 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#17936 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#17949 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_est#17970 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #upd_use_dense#17965 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #H_slice#17790, #W_alt#17933, #W_in_dense#17936, #upd_alt#17949, #upd_use_dense#17965, G, H, W, bc_update, d, nS0, paths, upd
# reuses kernel_0df9039b155b4b86b3d0ffe8abb8bb8a

# block kernel 85
# arguments: #H_slice#17790 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#17933 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#17936 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#17949 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##upd_alt#17949_nnz_count#17953 :: FiberTensorFType(ElementLevelFType(fv=0)), ###upd_alt#17949_nnz_count#17953_local#24026 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #W_alt#17933, #W_in_dense#17936, #upd_alt#17949, G, H, W, bc_update, d, nS0, paths, upd, ##upd_alt#17949_nnz_count#17953
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v5 = Finch.Tensor(Finch.SparseHashLevel{Int64}(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(UInt8[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Tuple{Int64,Int64,UInt8}[]), (1, 2)), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Int[0])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = 1
        v15 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_0e6499dcd7b64d368e02fcf614994067(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17)
        v11 .= 0.0
        for v33 = 1:v14
            for v34 = 1:v15
                let v35 = v0[v34,v33]
                    if !isequal(v35,false)
                        for v36 = 1:v17
                            v11[v34,v33] += ifelse(v35,(v1[v36,v34] * v2[Finch.follow(v36),v33]),0.0)
                        end
                    end
                end
            end
        end
        v13 .= 0
        for v37 = 1:v14
            for v38 = 1:v15
                v13[] += !isequal(v11[v38,v37],0.0)
            end
        end
        v12 .= 0
        v12[] := v13[]
        return v3,v4,v11,v1,v5,v2,v6,v7,v8,v9,v10,v12
    end
end)

# block kernel 86
# arguments: ##upd_alt#17949_stored#17971 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#17949_stored#17972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#17949_size#17973 :: FiberTensorFType(ElementLevelFType(fv=0)), ##upd_alt#17949_size#17974 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#17933 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#17936 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#17949 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_use_dense#17965 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_to_sparse#17975 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#17933, #W_in_dense#17936, #upd_alt#17949, #upd_to_sparse#17975, #upd_use_dense#17965, G, H, W, bc_update, d, nS0, paths, upd
# reuses kernel_8bf89fa6056e452c8a22f561df5fcda5

# block kernel 87
# arguments: #upd_alt#17949 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#17933 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#17936 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_use_dense#17965 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#17933, #W_in_dense#17936, #upd_alt#17949, #upd_use_dense#17965, G, H, W, bc_update, d, nS0, paths, upd
# reuses kernel_9341fe96c2ec4d80bb0fa646b43be694

# block kernel 88
# arguments: #H_slice#17790 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#17933 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#17936 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#17949 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_use_dense#17965 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#17933, #W_in_dense#17936, #upd_alt#17949, #upd_use_dense#17965, G, H, W, bc_update, d, nS0, paths, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v7 = Finch.Tensor(Finch.SparseHashLevel{Int64}(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(UInt8[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Tuple{Int64,Int64,UInt8}[]), (1, 2)), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Int[0])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v13 = 1
        v14 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_8c93373c609c48188cbf39b77a01dcd9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16)
        v12 .= 0.0
        for v32 = 1:v13
            for v33 = 1:v14
                let v34 = v0[v33,v32]
                    if !isequal(v34,false)
                        for v35 = 1:v16
                            let v36 = v2[Finch.follow(v35),v32]
                                let v37 = v1[v35,v33]
                                    if !isequal(ifelse(v34,(v37 * v36),0.0),0.0)
                                        v12[v33,v32] += ifelse(v34,(v37 * v36),0.0)
                                    end
                                end
                            end
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v1,v7,v2,v8,v9,v10,v11,v12
    end
end)

# block kernel 89
# arguments: #upd_use_dense#17965 :: FiberTensorFType(ElementLevelFType(fv=False)), #W_alt#17933 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#17936 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#17949 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#17952 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#17933, #W_in_dense#17936, #upd_alt#17949, #upd_in_dense#17952, G, H, W, bc_update, d, nS0, paths, upd
# reuses kernel_093d9495edc243b187b1a58909f35a52

# block kernel 90
# arguments: bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#17949 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#17933 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#17936 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_in_dense#17952 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#17933, #W_in_dense#17936, #upd_alt#17949, #upd_in_dense#17952, G, H, W, bc_update, d, nS0, paths, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v7 = Finch.Tensor(Finch.SparseHashLevel{Int64}(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(UInt8[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Tuple{Int64,Int64,UInt8}[]), (1, 2)), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Int[0])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_4f9d3b217e5e42c4976535c0b6c98f3b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        for v29 = 1:v12
            for v30 = 1:v13
                v0[v30,v29] += (v1[v30,v29] * v2[v30,v29])
            end
        end
        return v3,v4,v1,v5,v6,v7,v8,v0,v9,v10,v2,v11
    end
end)

# block kernel 91
# arguments: bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#17933 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#17936 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#17949 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#17952 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #W_alt#17933, #W_in_dense#17936, #upd_alt#17949, #upd_in_dense#17952, G, H, W, bc_update, d, nS0, paths, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v8 = Finch.Tensor(Finch.SparseHashLevel{Int64}(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(UInt8[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Tuple{Int64,Int64,UInt8}[]), (1, 2)), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Int[0])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_ad55e06c50554b6a88ede318d126b745(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        for v29 = 1:v12
            for v30 = 1:v13
                v0[v30,v29] += (v1[v30,v29] * v2[v30,v29])
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v0,v10,v11,v2,v1
    end
end)

# block kernel 92
# arguments: d :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#17933 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#17936 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#17949 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#17952 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #d#17798 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#17801 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#17933, #W_in_dense#17936, #condition#17801, #upd_alt#17949, #upd_in_dense#17952, G, H, W, bc_update, d, nS0, paths, upd
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v6 = Finch.Tensor(Finch.SparseHashLevel{Int64}(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(UInt8[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), Finch.PlusOneVector(FinchInterop.Buffer(Tuple{Int64,Int64,UInt8}[]), (1, 2)), Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Int[0])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1, Finch.PlusOneVector(FinchInterop.Buffer(Int64[])), FinchInterop.Buffer(Bool[]), Finch.PlusOneVector(FinchInterop.Buffer(Int64[]))), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v13 = Finch.Tensor(Finch.ElementLevel(false, FinchInterop.Buffer(Bool[])))
    Finch.@finch_kernel function kernel_68beb682317143d28abd165263817aea(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12[] := (v0[] - 1)
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= (v12[] > 2)
        return v1,v2,v13,v3,v4,v5,v6,v7,v8,v12,v9,v10,v11
    end
end)

# block kernel 93
# arguments: bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), centrality :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #centrality#17796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #nS0_local#24360 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: centrality
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, FinchInterop.Buffer(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, FinchInterop.Buffer(Float64[])), 1))
        v4 = Finch.Scalar{0, Int64}(0)
        v5 = 1
        v6 = 1
    Finch.@finch_kernel function kernel_308f73adcbce410e9fea9efe57fe4e4f(v0,v1,v2,v3,v4,v5,v6)
        v4 .= 0
        v4[] := v1[]
        v2 .= 0.0
        for v9 = 1:v5
            for v10 = 1:v6
                v2[v10] += v0[v10,v9]
            end
        end
        for v11 = 1:v6
            v3[v11] := (v2[v11] - v4[])
        end
        return v3
    end
end)

glam_alloc_1(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, glam_buffer(fill(Float64(0.0), d1 * d2))), d2, glam_index_buffer(zeros(Int64, d1 + 1)), glam_buffer(zeros(Bool, d1 * d2)), glam_index_buffer(Int64[])), d1))
const GLAM_POOL_1 = glam_pool(typeof(glam_alloc_1(1, 1)))
glam_alloc_2() = Finch.Tensor(Finch.ElementLevel(0, glam_buffer(Vector{Int64}(undef, 1))))
const GLAM_POOL_2 = glam_pool(typeof(glam_alloc_2()))
glam_alloc_3() = Finch.Tensor(Finch.ElementLevel(false, glam_buffer(Vector{Bool}(undef, 1))))
const GLAM_POOL_3 = glam_pool(typeof(glam_alloc_3()))
glam_alloc_4() = Finch.Tensor(Finch.ElementLevel(0.0, glam_buffer(Vector{Float64}(undef, 1))))
const GLAM_POOL_4 = glam_pool(typeof(glam_alloc_4()))
glam_alloc_5(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, glam_buffer(fill(Bool(false), d1 * d2))), d2, glam_index_buffer(zeros(Int64, d1 + 1)), glam_buffer(zeros(Bool, d1 * d2)), glam_index_buffer(Int64[])), d1))
const GLAM_POOL_5 = glam_pool(typeof(glam_alloc_5(1, 1)))
glam_alloc_6(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, glam_buffer(Vector{Bool}(undef, d1 * d2))), d2), d1))
const GLAM_POOL_6 = glam_pool(typeof(glam_alloc_6(1, 1)))
glam_alloc_7(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, glam_buffer(Vector{Float64}(undef, d1 * d2))), d2), d1))
const GLAM_POOL_7 = glam_pool(typeof(glam_alloc_7(1, 1)))
glam_alloc_8(d1) = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, glam_buffer(Vector{Float64}(undef, d1))), d1))
const GLAM_POOL_8 = glam_pool(typeof(glam_alloc_8(1)))

function betweenness(G, S)
    local nS0, nG0, paths, H, unvisited, _unvisited_nnz_count_17824, bc_update, W, upd, frontier, d, nonempty, __unvisited_nnz_count_17824_local_18025, _init_arg_17794, _init_arg_17795, _frontier_17793, _init_arg_17805, _init_arg_17806, _frontier_alt_17804, __frontier_alt_17804_nnz_count_17808, _frontier_in_dense_17807, _init_arg_17821, _init_arg_17822, _unvisited_alt_17820, _unvisited_in_dense_17823, _init_arg_17869, _init_arg_17870, __frontier_17793_alt_17868, ___frontier_17793_alt_17868_nnz_count_17872, __frontier_17793_in_dense_17871, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _init_arg_17800, __init_arg_17800_local_18343, _unvisited_size_17826, _unvisited_size_17827, _unvisited_stored_17828, _unvisited_stored_17829, _unvisited_est_17830, _unvisited_use_dense_17825, _unvisited_nnz_delta_18580, __unvisited_nnz_delta_18580_local_18658, _unvisited_stored_17831, _unvisited_stored_17832, _unvisited_size_17833, _unvisited_size_17834, _unvisited_to_sparse_17835, _unvisited_size_17836, _unvisited_size_17837, __unvisited_alt_17820_stored_17838, __unvisited_alt_17820_stored_17839, _unvisited_est_17840, __unvisited_nnz_count_17824_local_19042, _unvisited_stored_17841, _unvisited_stored_17842, _unvisited_size_17843, _unvisited_size_17844, _unvisited_to_sparse_17845, ___frontier_17793_alt_17868_size_17874, ___frontier_17793_alt_17868_size_17875, __frontier_alt_17804_stored_17876, _unvisited_stored_17877, __frontier_alt_17804_stored_17878, _unvisited_stored_17881, __frontier_17793_est_17882, __frontier_17793_use_dense_17873, ____frontier_17793_alt_17868_nnz_count_17872_local_19437, ___frontier_17793_alt_17868_stored_17883, ___frontier_17793_alt_17868_stored_17884, ___frontier_17793_alt_17868_size_17885, ___frontier_17793_alt_17868_size_17886, __frontier_17793_to_sparse_17887, ___frontier_17793_alt_17868_size_17889, ___frontier_17793_alt_17868_size_17890, __frontier_alt_17804_stored_17891, __unvisited_alt_17820_stored_17892, __frontier_alt_17804_stored_17893, __unvisited_alt_17820_stored_17896, __frontier_17793_est_17897, __frontier_17793_use_dense_17888, ____frontier_17793_alt_17868_nnz_count_17872_local_19914, ___frontier_17793_alt_17868_stored_17898, ___frontier_17793_alt_17868_stored_17899, ___frontier_17793_alt_17868_size_17900, ___frontier_17793_alt_17868_size_17901, __frontier_17793_to_sparse_17902, __init_arg_17800_local_18423, _unvisited_size_17847, _unvisited_size_17848, _unvisited_stored_17849, _unvisited_stored_17850, _unvisited_est_17851, _unvisited_use_dense_17846, _unvisited_nnz_delta_20380, __unvisited_nnz_delta_20380_local_20458, _unvisited_stored_17852, _unvisited_stored_17853, _unvisited_size_17854, _unvisited_size_17855, _unvisited_to_sparse_17856, _unvisited_size_17857, _unvisited_size_17858, __unvisited_alt_17820_stored_17859, __unvisited_alt_17820_stored_17860, _unvisited_est_17861, __unvisited_nnz_count_17824_local_20842, _unvisited_stored_17862, _unvisited_stored_17863, _unvisited_size_17864, _unvisited_size_17865, _unvisited_to_sparse_17866, ___frontier_17793_alt_17868_size_17904, ___frontier_17793_alt_17868_size_17905, _frontier_stored_17906, _unvisited_stored_17907, _frontier_stored_17908, _unvisited_stored_17911, __frontier_17793_est_17912, __frontier_17793_use_dense_17903, ____frontier_17793_alt_17868_nnz_count_17872_local_21237, ___frontier_17793_alt_17868_stored_17913, ___frontier_17793_alt_17868_stored_17914, ___frontier_17793_alt_17868_size_17915, ___frontier_17793_alt_17868_size_17916, __frontier_17793_to_sparse_17917, ___frontier_17793_alt_17868_size_17919, ___frontier_17793_alt_17868_size_17920, _frontier_stored_17921, __unvisited_alt_17820_stored_17922, _frontier_stored_17923, __unvisited_alt_17820_stored_17926, __frontier_17793_est_17927, __frontier_17793_use_dense_17918, ____frontier_17793_alt_17868_nnz_count_17872_local_21714, ___frontier_17793_alt_17868_stored_17928, ___frontier_17793_alt_17868_stored_17929, ___frontier_17793_alt_17868_size_17930, ___frontier_17793_alt_17868_size_17931, __frontier_17793_to_sparse_17932, __frontier_alt_17804_size_17810, __frontier_alt_17804_size_17811, __frontier_17793_stored_17812, __frontier_17793_stored_17813, _frontier_est_17814, _frontier_use_dense_17809, ___frontier_alt_17804_nnz_count_17808_local_22265, __frontier_alt_17804_stored_17815, __frontier_alt_17804_stored_17816, __frontier_alt_17804_size_17817, __frontier_alt_17804_size_17818, _frontier_to_sparse_17819, ___frontier_alt_17804_nnz_count_17808_local_22669, _nonempty_local_22990, _nonempty_local_23072, _unvisited_in_alt_17867, _condition_17801, _init_arg_17934, _init_arg_17935, _W_alt_17933, __W_alt_17933_nnz_count_17937, _W_in_dense_17936, _init_arg_17950, _init_arg_17951, _upd_alt_17949, __upd_alt_17949_nnz_count_17953, _upd_in_dense_17952, _H_size_17788, _H_size_17789, _H_slice_17787, _init_arg_17802, __init_arg_17802_local_23272, __W_alt_17933_size_17939, __W_alt_17933_size_17940, __H_slice_17787_stored_17941, __H_slice_17787_stored_17942, _W_est_17943, _W_use_dense_17938, ___W_alt_17933_nnz_count_17937_local_23381, __W_alt_17933_stored_17944, __W_alt_17933_stored_17945, __W_alt_17933_size_17946, __W_alt_17933_size_17947, _W_to_sparse_17948, _H_slice_17790, _init_arg_17803, __init_arg_17803_local_23625, __upd_alt_17949_size_17955, __upd_alt_17949_size_17956, __H_slice_17790_stored_17957, __H_slice_17790_stored_17958, _upd_est_17959, _upd_use_dense_17954, ___upd_alt_17949_nnz_count_17953_local_23733, __upd_alt_17949_stored_17960, __upd_alt_17949_stored_17961, __upd_alt_17949_size_17962, __upd_alt_17949_size_17963, _upd_to_sparse_17964, __upd_alt_17949_size_17966, __upd_alt_17949_size_17967, __H_slice_17790_stored_17968, __H_slice_17790_stored_17969, _upd_est_17970, _upd_use_dense_17965, ___upd_alt_17949_nnz_count_17953_local_24026, __upd_alt_17949_stored_17971, __upd_alt_17949_stored_17972, __upd_alt_17949_size_17973, __upd_alt_17949_size_17974, _upd_to_sparse_17975, _d_17798, centrality, _centrality_17796, _nS0_local_24360
    glam_args = (G, S, )
    nS0 = glam_size(S, 0)
    nG0 = glam_size(G, 0)
    paths = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, glam_buffer(fill(Float64(0.0), Int(nS0[]) * Int(nG0[])))), Int(nG0[])), Int(nS0[])))
    H = Finch.Tensor(Finch.SparseHashLevel{Int64}(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, glam_buffer(fill(Bool(false), 0))), Int(nG0[]), glam_index_buffer(zeros(Int64, 0 * Int(nS0[]) + 1)), glam_index_buffer(Int64[])), Int(nS0[])), Int(nG0[]), 1, Finch.SPARSE_HASH_POS_MULTIPLIER, glam_index_buffer(zeros(Int64, 2)), glam_buffer(UInt8[]), glam_index_buffer(Int64[]), Finch.PlusOneVector(glam_buffer(Tuple{Int64,Int64,UInt8}[]), (1, 2)), glam_index_buffer(Int64[]), glam_buffer(zeros(Int, 1))))
    unvisited = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, glam_buffer(fill(Bool(false), Int(nS0[]) * Int(nG0[])))), Int(nG0[])), Int(nS0[])))
    _unvisited_nnz_count_17824 = Finch.Tensor(Finch.ElementLevel(0, glam_buffer(fill(Int64(0), 1))))
    _unvisited_nnz_count_17824 = glam_release!(_unvisited_nnz_count_17824, glam_args)
    bc_update = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, glam_buffer(fill(Float64(0.0), Int(nS0[]) * Int(nG0[])))), Int(nG0[])), Int(nS0[])))
    W = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, glam_buffer(fill(Float64(0.0), Int(nS0[]) * Int(nG0[])))), Int(nG0[]), glam_index_buffer(zeros(Int64, Int(nS0[]) + 1)), glam_buffer(zeros(Bool, Int(nS0[]) * Int(nG0[]))), glam_index_buffer(Int64[])), Int(nS0[])))
    upd = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, glam_buffer(fill(Float64(0.0), Int(nS0[]) * Int(nG0[])))), Int(nG0[]), glam_index_buffer(zeros(Int64, Int(nS0[]) + 1)), glam_buffer(zeros(Bool, Int(nS0[]) * Int(nG0[]))), glam_index_buffer(Int64[])), Int(nS0[])))
    nG0 = glam_release!(nG0, glam_args)
    frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(S, 0), finch_size(S, 1), ))
    d = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    _unvisited_nnz_count_17824 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    __unvisited_nnz_count_17824_local_18025 = Finch.Scalar{0, Int64}(0)
    (G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, _unvisited_nnz_count_17824, ) = kernel_8ec23b7c6588454196690dd40717e1bb(S, paths, unvisited, G, H, W, bc_update, nS0, upd, frontier, d, nonempty, _unvisited_nnz_count_17824, __unvisited_nnz_count_17824_local_18025, finch_size(S, 0), finch_size(S, 1), finch_size(unvisited, 0), finch_size(unvisited, 1))
    __unvisited_nnz_count_17824_local_18025 = glam_release!(__unvisited_nnz_count_17824_local_18025, glam_args)
    _init_arg_17794 = glam_size(frontier, 0)
    _init_arg_17795 = glam_size(frontier, 1)
    _frontier_17793 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(0.0, glam_buffer(fill(Float64(0.0), Int(_init_arg_17794[]) * Int(_init_arg_17795[])))), Int(_init_arg_17795[]), glam_index_buffer(zeros(Int64, Int(_init_arg_17794[]) + 1)), glam_buffer(zeros(Bool, Int(_init_arg_17794[]) * Int(_init_arg_17795[]))), glam_index_buffer(Int64[])), Int(_init_arg_17794[])))
    _init_arg_17794 = glam_release!(_init_arg_17794, glam_args)
    _init_arg_17795 = glam_release!(_init_arg_17795, glam_args)
    _init_arg_17805 = glam_size(frontier, 0)
    _init_arg_17806 = glam_size(frontier, 1)
    _frontier_alt_17804 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, glam_buffer(fill(Float64(0.0), Int(_init_arg_17805[]) * Int(_init_arg_17806[])))), Int(_init_arg_17806[])), Int(_init_arg_17805[])))
    _init_arg_17805 = glam_release!(_init_arg_17805, glam_args)
    _init_arg_17806 = glam_release!(_init_arg_17806, glam_args)
    __frontier_alt_17804_nnz_count_17808 = Finch.Tensor(Finch.ElementLevel(0, glam_buffer(fill(Int64(0), 1))))
    _frontier_in_dense_17807 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_frontier_17793, _frontier_alt_17804, _frontier_in_dense_17807, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, ) = kernel_79f0901319064c208d27ffc98e829ded(_frontier_17793, _frontier_alt_17804, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, _frontier_in_dense_17807)
    _init_arg_17821 = glam_size(unvisited, 0)
    _init_arg_17822 = glam_size(unvisited, 1)
    _unvisited_alt_17820 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel{Int64}(Finch.ElementLevel(false, glam_buffer(fill(Bool(false), Int(_init_arg_17821[]) * Int(_init_arg_17822[])))), Int(_init_arg_17822[]), glam_index_buffer(zeros(Int64, Int(_init_arg_17821[]) + 1)), glam_buffer(zeros(Bool, Int(_init_arg_17821[]) * Int(_init_arg_17822[]))), glam_index_buffer(Int64[])), Int(_init_arg_17821[])))
    _init_arg_17821 = glam_release!(_init_arg_17821, glam_args)
    _init_arg_17822 = glam_release!(_init_arg_17822, glam_args)
    _unvisited_in_dense_17823 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_frontier_17793, _frontier_alt_17804, _frontier_in_dense_17807, _unvisited_alt_17820, _unvisited_in_dense_17823, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, ) = kernel_28b4d05dd8b24735939ffbbb0e054544(_frontier_17793, _frontier_alt_17804, _frontier_in_dense_17807, _unvisited_alt_17820, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, _unvisited_in_dense_17823)
    _init_arg_17869 = glam_size(_frontier_17793, 0)
    _init_arg_17870 = glam_size(_frontier_17793, 1)
    __frontier_17793_alt_17868 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, glam_buffer(fill(Float64(0.0), Int(_init_arg_17869[]) * Int(_init_arg_17870[])))), Int(_init_arg_17870[])), Int(_init_arg_17869[])))
    _init_arg_17869 = glam_release!(_init_arg_17869, glam_args)
    _init_arg_17870 = glam_release!(_init_arg_17870, glam_args)
    ___frontier_17793_alt_17868_nnz_count_17872 = Finch.Tensor(Finch.ElementLevel(0, glam_buffer(fill(Int64(0), 1))))
    __frontier_17793_in_dense_17871 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__frontier_17793_alt_17868, __frontier_17793_in_dense_17871, _frontier_17793, _frontier_alt_17804, _frontier_in_dense_17807, _unvisited_alt_17820, _unvisited_in_dense_17823, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, ) = kernel_cb3c749ec3024eb2bae9c9824167c165(__frontier_17793_alt_17868, _frontier_17793, _frontier_alt_17804, _frontier_in_dense_17807, _unvisited_alt_17820, _unvisited_in_dense_17823, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, __frontier_17793_in_dense_17871)
    _G_stored_17879 = glam_dimension_size(G, 0)
    _G_stored_17880 = glam_dimension_size(G, 1)
    _G_stored_17894 = glam_dimension_size(G, 0)
    _G_stored_17895 = glam_dimension_size(G, 1)
    _G_stored_17909 = glam_dimension_size(G, 0)
    _G_stored_17910 = glam_dimension_size(G, 1)
    _G_stored_17924 = glam_dimension_size(G, 0)
    _G_stored_17925 = glam_dimension_size(G, 1)
    while nonempty[]
        nonempty = glam_release!(nonempty, glam_args)
        (__frontier_17793_alt_17868, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_17793, _frontier_alt_17804, _frontier_in_dense_17807, _unvisited_alt_17820, _unvisited_in_dense_17823, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_e458d15dcb1f4e24b31314425c0ddc4d(d, __frontier_17793_alt_17868, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_17793, _frontier_alt_17804, _frontier_in_dense_17807, _unvisited_alt_17820, _unvisited_in_dense_17823, G, H, W, bc_update, frontier, nS0, paths, unvisited, upd)
        __frontier_17793_in_dense_17871 = glam_release!(__frontier_17793_in_dense_17871, glam_args)
        if _frontier_in_dense_17807[]
            _frontier_in_dense_17807 = glam_release!(_frontier_in_dense_17807, glam_args)
            _init_arg_17800 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            __init_arg_17800_local_18343 = Finch.Scalar{0, Int64}(0)
            (__frontier_17793_alt_17868, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_17793, _frontier_alt_17804, _unvisited_alt_17820, _unvisited_in_dense_17823, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_55a4313886f845b08d325ccc7578355a(paths, _frontier_alt_17804, d, H, __frontier_17793_alt_17868, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_17793, _unvisited_alt_17820, _unvisited_in_dense_17823, G, W, bc_update, frontier, nS0, unvisited, upd, _init_arg_17800, __init_arg_17800_local_18343, finch_size(paths, 0), finch_size(paths, 1))
            __init_arg_17800_local_18343 = glam_release!(__init_arg_17800_local_18343, glam_args)
            _init_arg_17800 = glam_release!(_init_arg_17800, glam_args)
            if _unvisited_in_dense_17823[]
                _unvisited_in_dense_17823 = glam_release!(_unvisited_in_dense_17823, glam_args)
                _unvisited_size_17826 = glam_size(unvisited, 0)
                _unvisited_size_17827 = glam_size(unvisited, 1)
                _unvisited_stored_17828 = glam_nnz(unvisited, _unvisited_nnz_count_17824, 0)
                _unvisited_stored_17829 = glam_nnz(unvisited, _unvisited_nnz_count_17824, 1)
                _unvisited_est_17830 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _unvisited_use_dense_17825 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_17793_alt_17868, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_17793, _frontier_alt_17804, _unvisited_alt_17820, _unvisited_use_dense_17825, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_15b22390e69d4bc783f6fe47814b3925(_unvisited_stored_17828, _unvisited_stored_17829, _unvisited_size_17826, _unvisited_size_17827, __frontier_17793_alt_17868, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_17793, _frontier_alt_17804, _unvisited_alt_17820, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_est_17830, _unvisited_use_dense_17825)
                _unvisited_est_17830 = glam_release!(_unvisited_est_17830, glam_args)
                _unvisited_size_17826 = glam_release!(_unvisited_size_17826, glam_args)
                _unvisited_size_17827 = glam_release!(_unvisited_size_17827, glam_args)
                _unvisited_stored_17828 = glam_release!(_unvisited_stored_17828, glam_args)
                _unvisited_stored_17829 = glam_release!(_unvisited_stored_17829, glam_args)
                if _unvisited_use_dense_17825[]
                    _unvisited_nnz_delta_18580 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __unvisited_nnz_delta_18580_local_18658 = Finch.Scalar{0, Int64}(0)
                    (__frontier_17793_alt_17868, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_17793, _frontier_alt_17804, _unvisited_alt_17820, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_nnz_count_17824, ) = kernel_39c619b7984842ecaa85ceab0dbcafdc(unvisited, _frontier_alt_17804, __frontier_17793_alt_17868, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_17793, _unvisited_alt_17820, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_nnz_count_17824, _unvisited_nnz_delta_18580, __unvisited_nnz_delta_18580_local_18658, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    __unvisited_nnz_delta_18580_local_18658 = glam_release!(__unvisited_nnz_delta_18580_local_18658, glam_args)
                    _unvisited_nnz_delta_18580 = glam_release!(_unvisited_nnz_delta_18580, glam_args)
                    _unvisited_use_dense_17825 = glam_release!(_unvisited_use_dense_17825, glam_args)
                    _unvisited_stored_17831 = glam_nnz(unvisited, _unvisited_nnz_count_17824, 0)
                    _unvisited_stored_17832 = glam_nnz(unvisited, _unvisited_nnz_count_17824, 1)
                    _unvisited_size_17833 = glam_size(unvisited, 0)
                    _unvisited_size_17834 = glam_size(unvisited, 1)
                    _unvisited_use_dense_17825 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _unvisited_to_sparse_17835 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_17793_alt_17868, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_17793, _frontier_alt_17804, _unvisited_alt_17820, _unvisited_to_sparse_17835, _unvisited_use_dense_17825, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_2ed154c3bda84e829b1d4e871ab804e2(_unvisited_stored_17831, _unvisited_stored_17832, _unvisited_size_17833, _unvisited_size_17834, __frontier_17793_alt_17868, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_17793, _frontier_alt_17804, _unvisited_alt_17820, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_use_dense_17825, _unvisited_to_sparse_17835)
                    _unvisited_size_17833 = glam_release!(_unvisited_size_17833, glam_args)
                    _unvisited_size_17834 = glam_release!(_unvisited_size_17834, glam_args)
                    _unvisited_stored_17831 = glam_release!(_unvisited_stored_17831, glam_args)
                    _unvisited_stored_17832 = glam_release!(_unvisited_stored_17832, glam_args)
                    if _unvisited_to_sparse_17835[]
                        _unvisited_to_sparse_17835 = glam_release!(_unvisited_to_sparse_17835, glam_args)
                        _unvisited_alt_17820 = glam_release!(_unvisited_alt_17820, glam_args)
                        _unvisited_alt_17820 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                        (__frontier_17793_alt_17868, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_17793, _frontier_alt_17804, _unvisited_alt_17820, _unvisited_use_dense_17825, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_51ea0c2ac7f14fa6bc65d46b20fd338f(unvisited, __frontier_17793_alt_17868, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_17793, _frontier_alt_17804, _unvisited_use_dense_17825, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_alt_17820, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    else
                        _unvisited_to_sparse_17835 = glam_release!(_unvisited_to_sparse_17835, glam_args)
                    end
                else
                    _unvisited_alt_17820 = glam_release!(_unvisited_alt_17820, glam_args)
                    _unvisited_alt_17820 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                    (__frontier_17793_alt_17868, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_17793, _frontier_alt_17804, _unvisited_alt_17820, _unvisited_use_dense_17825, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_e984b6decd6c4bcdac9c84053a462a75(unvisited, _frontier_alt_17804, __frontier_17793_alt_17868, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_17793, _unvisited_use_dense_17825, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_alt_17820, finch_size(unvisited, 0), finch_size(unvisited, 1))
                end
            else
                _unvisited_in_dense_17823 = glam_release!(_unvisited_in_dense_17823, glam_args)
                _unvisited_size_17836 = glam_size(unvisited, 0)
                _unvisited_size_17837 = glam_size(unvisited, 1)
                __unvisited_alt_17820_stored_17838 = glam_dimension_size(_unvisited_alt_17820, 0)
                __unvisited_alt_17820_stored_17839 = glam_dimension_size(_unvisited_alt_17820, 1)
                _unvisited_est_17840 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _unvisited_use_dense_17825 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_17793_alt_17868, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_17793, _frontier_alt_17804, _unvisited_alt_17820, _unvisited_use_dense_17825, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_15b22390e69d4bc783f6fe47814b3925(__unvisited_alt_17820_stored_17838, __unvisited_alt_17820_stored_17839, _unvisited_size_17836, _unvisited_size_17837, __frontier_17793_alt_17868, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_17793, _frontier_alt_17804, _unvisited_alt_17820, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_est_17840, _unvisited_use_dense_17825)
                __unvisited_alt_17820_stored_17838 = glam_release!(__unvisited_alt_17820_stored_17838, glam_args)
                __unvisited_alt_17820_stored_17839 = glam_release!(__unvisited_alt_17820_stored_17839, glam_args)
                _unvisited_est_17840 = glam_release!(_unvisited_est_17840, glam_args)
                _unvisited_size_17836 = glam_release!(_unvisited_size_17836, glam_args)
                _unvisited_size_17837 = glam_release!(_unvisited_size_17837, glam_args)
                if _unvisited_use_dense_17825[]
                    _unvisited_nnz_count_17824 = glam_release!(_unvisited_nnz_count_17824, glam_args)
                    unvisited = glam_release!(unvisited, glam_args)
                    unvisited = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_unvisited_alt_17820, 0), finch_size(_unvisited_alt_17820, 1), ))
                    _unvisited_nnz_count_17824 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __unvisited_nnz_count_17824_local_19042 = Finch.Scalar{0, Int64}(0)
                    (__frontier_17793_alt_17868, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_17793, _frontier_alt_17804, _unvisited_alt_17820, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_nnz_count_17824, ) = kernel_add797ce1a304df3a07db559be369698(_unvisited_alt_17820, _frontier_alt_17804, __frontier_17793_alt_17868, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_17793, G, H, W, bc_update, d, frontier, nS0, paths, upd, unvisited, _unvisited_nnz_count_17824, __unvisited_nnz_count_17824_local_19042, finch_size(_unvisited_alt_17820, 0), finch_size(_unvisited_alt_17820, 1))
                    __unvisited_nnz_count_17824_local_19042 = glam_release!(__unvisited_nnz_count_17824_local_19042, glam_args)
                    _unvisited_use_dense_17825 = glam_release!(_unvisited_use_dense_17825, glam_args)
                    _unvisited_stored_17841 = glam_nnz(unvisited, _unvisited_nnz_count_17824, 0)
                    _unvisited_stored_17842 = glam_nnz(unvisited, _unvisited_nnz_count_17824, 1)
                    _unvisited_size_17843 = glam_size(unvisited, 0)
                    _unvisited_size_17844 = glam_size(unvisited, 1)
                    _unvisited_use_dense_17825 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _unvisited_to_sparse_17845 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_17793_alt_17868, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_17793, _frontier_alt_17804, _unvisited_alt_17820, _unvisited_to_sparse_17845, _unvisited_use_dense_17825, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_2ed154c3bda84e829b1d4e871ab804e2(_unvisited_stored_17841, _unvisited_stored_17842, _unvisited_size_17843, _unvisited_size_17844, __frontier_17793_alt_17868, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_17793, _frontier_alt_17804, _unvisited_alt_17820, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_use_dense_17825, _unvisited_to_sparse_17845)
                    _unvisited_size_17843 = glam_release!(_unvisited_size_17843, glam_args)
                    _unvisited_size_17844 = glam_release!(_unvisited_size_17844, glam_args)
                    _unvisited_stored_17841 = glam_release!(_unvisited_stored_17841, glam_args)
                    _unvisited_stored_17842 = glam_release!(_unvisited_stored_17842, glam_args)
                    if _unvisited_to_sparse_17845[]
                        _unvisited_to_sparse_17845 = glam_release!(_unvisited_to_sparse_17845, glam_args)
                        _unvisited_alt_17820 = glam_release!(_unvisited_alt_17820, glam_args)
                        _unvisited_alt_17820 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                        (__frontier_17793_alt_17868, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_17793, _frontier_alt_17804, _unvisited_alt_17820, _unvisited_use_dense_17825, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_51ea0c2ac7f14fa6bc65d46b20fd338f(unvisited, __frontier_17793_alt_17868, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_17793, _frontier_alt_17804, _unvisited_use_dense_17825, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_alt_17820, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    else
                        _unvisited_to_sparse_17845 = glam_release!(_unvisited_to_sparse_17845, glam_args)
                    end
                else
                    (__frontier_17793_alt_17868, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_17793, _frontier_alt_17804, _unvisited_alt_17820, _unvisited_use_dense_17825, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_a28329fee7b74ad8bdde073d28f999b6(_unvisited_alt_17820, _frontier_alt_17804, __frontier_17793_alt_17868, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_17793, _unvisited_use_dense_17825, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, finch_size(_unvisited_alt_17820, 0), finch_size(_unvisited_alt_17820, 1))
                end
            end
            _unvisited_in_dense_17823 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__frontier_17793_alt_17868, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_17793, _frontier_alt_17804, _unvisited_alt_17820, _unvisited_in_dense_17823, _unvisited_use_dense_17825, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_326353853fe949518cfb8fb03060075e(_unvisited_use_dense_17825, __frontier_17793_alt_17868, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_17793, _frontier_alt_17804, _unvisited_alt_17820, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_in_dense_17823)
            if _unvisited_use_dense_17825[]
                _unvisited_use_dense_17825 = glam_release!(_unvisited_use_dense_17825, glam_args)
                ___frontier_17793_alt_17868_size_17874 = glam_size(__frontier_17793_alt_17868, 0)
                ___frontier_17793_alt_17868_size_17875 = glam_size(__frontier_17793_alt_17868, 1)
                __frontier_alt_17804_stored_17876 = glam_nnz(_frontier_alt_17804, __frontier_alt_17804_nnz_count_17808, 0)
                _unvisited_stored_17877 = glam_nnz(unvisited, _unvisited_nnz_count_17824, 0)
                __frontier_alt_17804_stored_17878 = glam_nnz(_frontier_alt_17804, __frontier_alt_17804_nnz_count_17808, 1)
                _unvisited_stored_17881 = glam_nnz(unvisited, _unvisited_nnz_count_17824, 1)
                __frontier_17793_est_17882 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __frontier_17793_use_dense_17873 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_17793_alt_17868, __frontier_17793_use_dense_17873, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_17793, _frontier_alt_17804, _unvisited_alt_17820, _unvisited_in_dense_17823, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_507e336eb615458ca8bcc05b0073c911(__frontier_alt_17804_stored_17876, _unvisited_stored_17877, __frontier_alt_17804_stored_17878, _G_stored_17879, _G_stored_17880, _unvisited_stored_17881, ___frontier_17793_alt_17868_size_17874, ___frontier_17793_alt_17868_size_17875, __frontier_17793_alt_17868, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_17793, _frontier_alt_17804, _unvisited_alt_17820, _unvisited_in_dense_17823, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_17793_est_17882, __frontier_17793_use_dense_17873)
                ___frontier_17793_alt_17868_size_17874 = glam_release!(___frontier_17793_alt_17868_size_17874, glam_args)
                ___frontier_17793_alt_17868_size_17875 = glam_release!(___frontier_17793_alt_17868_size_17875, glam_args)
                __frontier_17793_est_17882 = glam_release!(__frontier_17793_est_17882, glam_args)
                __frontier_alt_17804_stored_17876 = glam_release!(__frontier_alt_17804_stored_17876, glam_args)
                __frontier_alt_17804_stored_17878 = glam_release!(__frontier_alt_17804_stored_17878, glam_args)
                _unvisited_stored_17877 = glam_release!(_unvisited_stored_17877, glam_args)
                _unvisited_stored_17881 = glam_release!(_unvisited_stored_17881, glam_args)
                if __frontier_17793_use_dense_17873[]
                    ___frontier_17793_alt_17868_nnz_count_17872 = glam_release!(___frontier_17793_alt_17868_nnz_count_17872, glam_args)
                    __frontier_17793_alt_17868 = glam_release!(__frontier_17793_alt_17868, glam_args)
                    __frontier_17793_alt_17868 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_frontier_alt_17804, 0), finch_size(G, 1), ))
                    ___frontier_17793_alt_17868_nnz_count_17872 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    ____frontier_17793_alt_17868_nnz_count_17872_local_19437 = Finch.Scalar{0, Int64}(0)
                    (__frontier_17793_alt_17868, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_17793, _frontier_alt_17804, _unvisited_alt_17820, _unvisited_in_dense_17823, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_17793_alt_17868_nnz_count_17872, ) = kernel_d571e64d08624bc58cfb5f4a41f1d90c(_frontier_alt_17804, G, unvisited, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_17793, _unvisited_alt_17820, _unvisited_in_dense_17823, H, W, bc_update, d, frontier, nS0, paths, upd, __frontier_17793_alt_17868, ___frontier_17793_alt_17868_nnz_count_17872, ____frontier_17793_alt_17868_nnz_count_17872_local_19437, finch_size(_frontier_alt_17804, 0), finch_size(_frontier_alt_17804, 1), finch_size(G, 1))
                    ____frontier_17793_alt_17868_nnz_count_17872_local_19437 = glam_release!(____frontier_17793_alt_17868_nnz_count_17872_local_19437, glam_args)
                    __frontier_17793_use_dense_17873 = glam_release!(__frontier_17793_use_dense_17873, glam_args)
                    ___frontier_17793_alt_17868_stored_17883 = glam_nnz(__frontier_17793_alt_17868, ___frontier_17793_alt_17868_nnz_count_17872, 0)
                    ___frontier_17793_alt_17868_stored_17884 = glam_nnz(__frontier_17793_alt_17868, ___frontier_17793_alt_17868_nnz_count_17872, 1)
                    ___frontier_17793_alt_17868_size_17885 = glam_size(__frontier_17793_alt_17868, 0)
                    ___frontier_17793_alt_17868_size_17886 = glam_size(__frontier_17793_alt_17868, 1)
                    __frontier_17793_use_dense_17873 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_17793_to_sparse_17887 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_17793_alt_17868, __frontier_17793_to_sparse_17887, __frontier_17793_use_dense_17873, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_17793, _frontier_alt_17804, _unvisited_alt_17820, _unvisited_in_dense_17823, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_d2db28de0edc4b2f9feb7ced412104f2(___frontier_17793_alt_17868_stored_17883, ___frontier_17793_alt_17868_stored_17884, ___frontier_17793_alt_17868_size_17885, ___frontier_17793_alt_17868_size_17886, __frontier_17793_alt_17868, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_17793, _frontier_alt_17804, _unvisited_alt_17820, _unvisited_in_dense_17823, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_17793_use_dense_17873, __frontier_17793_to_sparse_17887)
                    ___frontier_17793_alt_17868_size_17885 = glam_release!(___frontier_17793_alt_17868_size_17885, glam_args)
                    ___frontier_17793_alt_17868_size_17886 = glam_release!(___frontier_17793_alt_17868_size_17886, glam_args)
                    ___frontier_17793_alt_17868_stored_17883 = glam_release!(___frontier_17793_alt_17868_stored_17883, glam_args)
                    ___frontier_17793_alt_17868_stored_17884 = glam_release!(___frontier_17793_alt_17868_stored_17884, glam_args)
                    if __frontier_17793_to_sparse_17887[]
                        __frontier_17793_to_sparse_17887 = glam_release!(__frontier_17793_to_sparse_17887, glam_args)
                        _frontier_17793 = glam_release!(_frontier_17793, glam_args)
                        _frontier_17793 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_17793_alt_17868, 0), finch_size(__frontier_17793_alt_17868, 1), ))
                        (__frontier_17793_alt_17868, __frontier_17793_use_dense_17873, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_17793, _frontier_alt_17804, _unvisited_alt_17820, _unvisited_in_dense_17823, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_b9f94a1719984e0f94d2417c438f02c3(__frontier_17793_alt_17868, __frontier_17793_use_dense_17873, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_alt_17804, _unvisited_alt_17820, _unvisited_in_dense_17823, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_17793, finch_size(__frontier_17793_alt_17868, 0), finch_size(__frontier_17793_alt_17868, 1))
                    else
                        __frontier_17793_to_sparse_17887 = glam_release!(__frontier_17793_to_sparse_17887, glam_args)
                    end
                else
                    _frontier_17793 = glam_release!(_frontier_17793, glam_args)
                    _frontier_17793 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_alt_17804, 0), finch_size(G, 1), ))
                    (__frontier_17793_alt_17868, __frontier_17793_use_dense_17873, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_17793, _frontier_alt_17804, _unvisited_alt_17820, _unvisited_in_dense_17823, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_d17bf86a9b874a729d04564b66af908e(_frontier_alt_17804, G, unvisited, __frontier_17793_alt_17868, __frontier_17793_use_dense_17873, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _unvisited_alt_17820, _unvisited_in_dense_17823, H, W, bc_update, d, frontier, nS0, paths, upd, _frontier_17793, finch_size(_frontier_alt_17804, 0), finch_size(_frontier_alt_17804, 1), finch_size(G, 1))
                end
                __frontier_17793_in_dense_17871 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_17793_alt_17868, __frontier_17793_in_dense_17871, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_17793, _frontier_alt_17804, _unvisited_alt_17820, _unvisited_in_dense_17823, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_562d7533353749e1a31d08299a52f015(__frontier_17793_use_dense_17873, __frontier_17793_alt_17868, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_17793, _frontier_alt_17804, _unvisited_alt_17820, _unvisited_in_dense_17823, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_17793_in_dense_17871)
                __frontier_17793_use_dense_17873 = glam_release!(__frontier_17793_use_dense_17873, glam_args)
            else
                _unvisited_use_dense_17825 = glam_release!(_unvisited_use_dense_17825, glam_args)
                ___frontier_17793_alt_17868_size_17889 = glam_size(__frontier_17793_alt_17868, 0)
                ___frontier_17793_alt_17868_size_17890 = glam_size(__frontier_17793_alt_17868, 1)
                __frontier_alt_17804_stored_17891 = glam_nnz(_frontier_alt_17804, __frontier_alt_17804_nnz_count_17808, 0)
                __unvisited_alt_17820_stored_17892 = glam_dimension_size(_unvisited_alt_17820, 0)
                __frontier_alt_17804_stored_17893 = glam_nnz(_frontier_alt_17804, __frontier_alt_17804_nnz_count_17808, 1)
                __unvisited_alt_17820_stored_17896 = glam_dimension_size(_unvisited_alt_17820, 1)
                __frontier_17793_est_17897 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __frontier_17793_use_dense_17888 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_17793_alt_17868, __frontier_17793_use_dense_17888, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_17793, _frontier_alt_17804, _unvisited_alt_17820, _unvisited_in_dense_17823, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_730fa82629e242b080d703c3ba719030(__frontier_alt_17804_stored_17891, __unvisited_alt_17820_stored_17892, __frontier_alt_17804_stored_17893, _G_stored_17894, _G_stored_17895, __unvisited_alt_17820_stored_17896, ___frontier_17793_alt_17868_size_17889, ___frontier_17793_alt_17868_size_17890, __frontier_17793_alt_17868, _G_stored_17879, _G_stored_17880, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_17793, _frontier_alt_17804, _unvisited_alt_17820, _unvisited_in_dense_17823, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_17793_est_17897, __frontier_17793_use_dense_17888)
                ___frontier_17793_alt_17868_size_17889 = glam_release!(___frontier_17793_alt_17868_size_17889, glam_args)
                ___frontier_17793_alt_17868_size_17890 = glam_release!(___frontier_17793_alt_17868_size_17890, glam_args)
                __frontier_17793_est_17897 = glam_release!(__frontier_17793_est_17897, glam_args)
                __frontier_alt_17804_stored_17891 = glam_release!(__frontier_alt_17804_stored_17891, glam_args)
                __frontier_alt_17804_stored_17893 = glam_release!(__frontier_alt_17804_stored_17893, glam_args)
                __unvisited_alt_17820_stored_17892 = glam_release!(__unvisited_alt_17820_stored_17892, glam_args)
                __unvisited_alt_17820_stored_17896 = glam_release!(__unvisited_alt_17820_stored_17896, glam_args)
                if __frontier_17793_use_dense_17888[]
                    ___frontier_17793_alt_17868_nnz_count_17872 = glam_release!(___frontier_17793_alt_17868_nnz_count_17872, glam_args)
                    __frontier_17793_alt_17868 = glam_release!(__frontier_17793_alt_17868, glam_args)
                    __frontier_17793_alt_17868 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_frontier_alt_17804, 0), finch_size(G, 1), ))
                    ___frontier_17793_alt_17868_nnz_count_17872 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    ____frontier_17793_alt_17868_nnz_count_17872_local_19914 = Finch.Scalar{0, Int64}(0)
                    (__frontier_17793_alt_17868, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_17793, _frontier_alt_17804, _unvisited_alt_17820, _unvisited_in_dense_17823, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_17793_alt_17868_nnz_count_17872, ) = kernel_515be0a327d54d04aee8d04c757f3f38(_frontier_alt_17804, G, _unvisited_alt_17820, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_17793, _unvisited_in_dense_17823, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_17793_alt_17868, ___frontier_17793_alt_17868_nnz_count_17872, ____frontier_17793_alt_17868_nnz_count_17872_local_19914, finch_size(_frontier_alt_17804, 0), finch_size(_frontier_alt_17804, 1), finch_size(G, 1))
                    ____frontier_17793_alt_17868_nnz_count_17872_local_19914 = glam_release!(____frontier_17793_alt_17868_nnz_count_17872_local_19914, glam_args)
                    __frontier_17793_use_dense_17888 = glam_release!(__frontier_17793_use_dense_17888, glam_args)
                    ___frontier_17793_alt_17868_stored_17898 = glam_nnz(__frontier_17793_alt_17868, ___frontier_17793_alt_17868_nnz_count_17872, 0)
                    ___frontier_17793_alt_17868_stored_17899 = glam_nnz(__frontier_17793_alt_17868, ___frontier_17793_alt_17868_nnz_count_17872, 1)
                    ___frontier_17793_alt_17868_size_17900 = glam_size(__frontier_17793_alt_17868, 0)
                    ___frontier_17793_alt_17868_size_17901 = glam_size(__frontier_17793_alt_17868, 1)
                    __frontier_17793_use_dense_17888 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_17793_to_sparse_17902 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_17793_alt_17868, __frontier_17793_to_sparse_17902, __frontier_17793_use_dense_17888, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_17793, _frontier_alt_17804, _unvisited_alt_17820, _unvisited_in_dense_17823, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_d2db28de0edc4b2f9feb7ced412104f2(___frontier_17793_alt_17868_stored_17898, ___frontier_17793_alt_17868_stored_17899, ___frontier_17793_alt_17868_size_17900, ___frontier_17793_alt_17868_size_17901, __frontier_17793_alt_17868, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_17793, _frontier_alt_17804, _unvisited_alt_17820, _unvisited_in_dense_17823, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_17793_use_dense_17888, __frontier_17793_to_sparse_17902)
                    ___frontier_17793_alt_17868_size_17900 = glam_release!(___frontier_17793_alt_17868_size_17900, glam_args)
                    ___frontier_17793_alt_17868_size_17901 = glam_release!(___frontier_17793_alt_17868_size_17901, glam_args)
                    ___frontier_17793_alt_17868_stored_17898 = glam_release!(___frontier_17793_alt_17868_stored_17898, glam_args)
                    ___frontier_17793_alt_17868_stored_17899 = glam_release!(___frontier_17793_alt_17868_stored_17899, glam_args)
                    if __frontier_17793_to_sparse_17902[]
                        __frontier_17793_to_sparse_17902 = glam_release!(__frontier_17793_to_sparse_17902, glam_args)
                        _frontier_17793 = glam_release!(_frontier_17793, glam_args)
                        _frontier_17793 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_17793_alt_17868, 0), finch_size(__frontier_17793_alt_17868, 1), ))
                        (__frontier_17793_alt_17868, __frontier_17793_use_dense_17888, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_17793, _frontier_alt_17804, _unvisited_alt_17820, _unvisited_in_dense_17823, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_b9f94a1719984e0f94d2417c438f02c3(__frontier_17793_alt_17868, __frontier_17793_use_dense_17888, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_alt_17804, _unvisited_alt_17820, _unvisited_in_dense_17823, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_17793, finch_size(__frontier_17793_alt_17868, 0), finch_size(__frontier_17793_alt_17868, 1))
                    else
                        __frontier_17793_to_sparse_17902 = glam_release!(__frontier_17793_to_sparse_17902, glam_args)
                    end
                else
                    _frontier_17793 = glam_release!(_frontier_17793, glam_args)
                    _frontier_17793 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_alt_17804, 0), finch_size(G, 1), ))
                    (__frontier_17793_alt_17868, __frontier_17793_use_dense_17888, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_17793, _frontier_alt_17804, _unvisited_alt_17820, _unvisited_in_dense_17823, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_d4ff72175b444fbea3de2f9a298ff5aa(_frontier_alt_17804, G, _unvisited_alt_17820, __frontier_17793_alt_17868, __frontier_17793_use_dense_17888, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _unvisited_in_dense_17823, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_17793, finch_size(_frontier_alt_17804, 0), finch_size(_frontier_alt_17804, 1), finch_size(G, 1))
                end
                __frontier_17793_in_dense_17871 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_17793_alt_17868, __frontier_17793_in_dense_17871, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_17793, _frontier_alt_17804, _unvisited_alt_17820, _unvisited_in_dense_17823, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_562d7533353749e1a31d08299a52f015(__frontier_17793_use_dense_17888, __frontier_17793_alt_17868, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_17793, _frontier_alt_17804, _unvisited_alt_17820, _unvisited_in_dense_17823, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_17793_in_dense_17871)
                __frontier_17793_use_dense_17888 = glam_release!(__frontier_17793_use_dense_17888, glam_args)
            end
        else
            _frontier_in_dense_17807 = glam_release!(_frontier_in_dense_17807, glam_args)
            _init_arg_17800 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            __init_arg_17800_local_18423 = Finch.Scalar{0, Int64}(0)
            (__frontier_17793_alt_17868, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_17793, _frontier_alt_17804, _unvisited_alt_17820, _unvisited_in_dense_17823, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_7c81919a74564d4490fcb7f89f895305(paths, frontier, d, H, __frontier_17793_alt_17868, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_17793, _frontier_alt_17804, _unvisited_alt_17820, _unvisited_in_dense_17823, G, W, bc_update, nS0, unvisited, upd, _init_arg_17800, __init_arg_17800_local_18423, finch_size(paths, 0), finch_size(paths, 1))
            __init_arg_17800_local_18423 = glam_release!(__init_arg_17800_local_18423, glam_args)
            _init_arg_17800 = glam_release!(_init_arg_17800, glam_args)
            if _unvisited_in_dense_17823[]
                _unvisited_in_dense_17823 = glam_release!(_unvisited_in_dense_17823, glam_args)
                _unvisited_size_17847 = glam_size(unvisited, 0)
                _unvisited_size_17848 = glam_size(unvisited, 1)
                _unvisited_stored_17849 = glam_nnz(unvisited, _unvisited_nnz_count_17824, 0)
                _unvisited_stored_17850 = glam_nnz(unvisited, _unvisited_nnz_count_17824, 1)
                _unvisited_est_17851 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _unvisited_use_dense_17846 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_17793_alt_17868, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_17793, _frontier_alt_17804, _unvisited_alt_17820, _unvisited_use_dense_17846, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_15b22390e69d4bc783f6fe47814b3925(_unvisited_stored_17849, _unvisited_stored_17850, _unvisited_size_17847, _unvisited_size_17848, __frontier_17793_alt_17868, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_17793, _frontier_alt_17804, _unvisited_alt_17820, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_est_17851, _unvisited_use_dense_17846)
                _unvisited_est_17851 = glam_release!(_unvisited_est_17851, glam_args)
                _unvisited_size_17847 = glam_release!(_unvisited_size_17847, glam_args)
                _unvisited_size_17848 = glam_release!(_unvisited_size_17848, glam_args)
                _unvisited_stored_17849 = glam_release!(_unvisited_stored_17849, glam_args)
                _unvisited_stored_17850 = glam_release!(_unvisited_stored_17850, glam_args)
                if _unvisited_use_dense_17846[]
                    _unvisited_nnz_delta_20380 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __unvisited_nnz_delta_20380_local_20458 = Finch.Scalar{0, Int64}(0)
                    (__frontier_17793_alt_17868, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_17793, _frontier_alt_17804, _unvisited_alt_17820, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_nnz_count_17824, ) = kernel_3e960ac2f7094066a01bedcd4275718c(unvisited, frontier, __frontier_17793_alt_17868, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_17793, _frontier_alt_17804, _unvisited_alt_17820, G, H, W, bc_update, d, nS0, paths, upd, _unvisited_nnz_count_17824, _unvisited_nnz_delta_20380, __unvisited_nnz_delta_20380_local_20458, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    __unvisited_nnz_delta_20380_local_20458 = glam_release!(__unvisited_nnz_delta_20380_local_20458, glam_args)
                    _unvisited_nnz_delta_20380 = glam_release!(_unvisited_nnz_delta_20380, glam_args)
                    _unvisited_use_dense_17846 = glam_release!(_unvisited_use_dense_17846, glam_args)
                    _unvisited_stored_17852 = glam_nnz(unvisited, _unvisited_nnz_count_17824, 0)
                    _unvisited_stored_17853 = glam_nnz(unvisited, _unvisited_nnz_count_17824, 1)
                    _unvisited_size_17854 = glam_size(unvisited, 0)
                    _unvisited_size_17855 = glam_size(unvisited, 1)
                    _unvisited_use_dense_17846 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _unvisited_to_sparse_17856 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_17793_alt_17868, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_17793, _frontier_alt_17804, _unvisited_alt_17820, _unvisited_to_sparse_17856, _unvisited_use_dense_17846, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_2ed154c3bda84e829b1d4e871ab804e2(_unvisited_stored_17852, _unvisited_stored_17853, _unvisited_size_17854, _unvisited_size_17855, __frontier_17793_alt_17868, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_17793, _frontier_alt_17804, _unvisited_alt_17820, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_use_dense_17846, _unvisited_to_sparse_17856)
                    _unvisited_size_17854 = glam_release!(_unvisited_size_17854, glam_args)
                    _unvisited_size_17855 = glam_release!(_unvisited_size_17855, glam_args)
                    _unvisited_stored_17852 = glam_release!(_unvisited_stored_17852, glam_args)
                    _unvisited_stored_17853 = glam_release!(_unvisited_stored_17853, glam_args)
                    if _unvisited_to_sparse_17856[]
                        _unvisited_to_sparse_17856 = glam_release!(_unvisited_to_sparse_17856, glam_args)
                        _unvisited_alt_17820 = glam_release!(_unvisited_alt_17820, glam_args)
                        _unvisited_alt_17820 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                        (__frontier_17793_alt_17868, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_17793, _frontier_alt_17804, _unvisited_alt_17820, _unvisited_use_dense_17846, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_51ea0c2ac7f14fa6bc65d46b20fd338f(unvisited, __frontier_17793_alt_17868, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_17793, _frontier_alt_17804, _unvisited_use_dense_17846, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_alt_17820, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    else
                        _unvisited_to_sparse_17856 = glam_release!(_unvisited_to_sparse_17856, glam_args)
                    end
                else
                    _unvisited_alt_17820 = glam_release!(_unvisited_alt_17820, glam_args)
                    _unvisited_alt_17820 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                    (__frontier_17793_alt_17868, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_17793, _frontier_alt_17804, _unvisited_alt_17820, _unvisited_use_dense_17846, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_f16cb2188c4e46c490ae9ed760217a1b(unvisited, frontier, __frontier_17793_alt_17868, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_17793, _frontier_alt_17804, _unvisited_use_dense_17846, G, H, W, bc_update, d, nS0, paths, upd, _unvisited_alt_17820, finch_size(unvisited, 0), finch_size(unvisited, 1))
                end
            else
                _unvisited_in_dense_17823 = glam_release!(_unvisited_in_dense_17823, glam_args)
                _unvisited_size_17857 = glam_size(unvisited, 0)
                _unvisited_size_17858 = glam_size(unvisited, 1)
                __unvisited_alt_17820_stored_17859 = glam_dimension_size(_unvisited_alt_17820, 0)
                __unvisited_alt_17820_stored_17860 = glam_dimension_size(_unvisited_alt_17820, 1)
                _unvisited_est_17861 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _unvisited_use_dense_17846 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_17793_alt_17868, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_17793, _frontier_alt_17804, _unvisited_alt_17820, _unvisited_use_dense_17846, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_15b22390e69d4bc783f6fe47814b3925(__unvisited_alt_17820_stored_17859, __unvisited_alt_17820_stored_17860, _unvisited_size_17857, _unvisited_size_17858, __frontier_17793_alt_17868, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_17793, _frontier_alt_17804, _unvisited_alt_17820, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_est_17861, _unvisited_use_dense_17846)
                __unvisited_alt_17820_stored_17859 = glam_release!(__unvisited_alt_17820_stored_17859, glam_args)
                __unvisited_alt_17820_stored_17860 = glam_release!(__unvisited_alt_17820_stored_17860, glam_args)
                _unvisited_est_17861 = glam_release!(_unvisited_est_17861, glam_args)
                _unvisited_size_17857 = glam_release!(_unvisited_size_17857, glam_args)
                _unvisited_size_17858 = glam_release!(_unvisited_size_17858, glam_args)
                if _unvisited_use_dense_17846[]
                    _unvisited_nnz_count_17824 = glam_release!(_unvisited_nnz_count_17824, glam_args)
                    unvisited = glam_release!(unvisited, glam_args)
                    unvisited = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_unvisited_alt_17820, 0), finch_size(_unvisited_alt_17820, 1), ))
                    _unvisited_nnz_count_17824 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __unvisited_nnz_count_17824_local_20842 = Finch.Scalar{0, Int64}(0)
                    (__frontier_17793_alt_17868, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_17793, _frontier_alt_17804, _unvisited_alt_17820, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_nnz_count_17824, ) = kernel_144415a23f6747ad86c3b5c330c638f2(_unvisited_alt_17820, frontier, __frontier_17793_alt_17868, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_17793, _frontier_alt_17804, G, H, W, bc_update, d, nS0, paths, upd, unvisited, _unvisited_nnz_count_17824, __unvisited_nnz_count_17824_local_20842, finch_size(_unvisited_alt_17820, 0), finch_size(_unvisited_alt_17820, 1))
                    __unvisited_nnz_count_17824_local_20842 = glam_release!(__unvisited_nnz_count_17824_local_20842, glam_args)
                    _unvisited_use_dense_17846 = glam_release!(_unvisited_use_dense_17846, glam_args)
                    _unvisited_stored_17862 = glam_nnz(unvisited, _unvisited_nnz_count_17824, 0)
                    _unvisited_stored_17863 = glam_nnz(unvisited, _unvisited_nnz_count_17824, 1)
                    _unvisited_size_17864 = glam_size(unvisited, 0)
                    _unvisited_size_17865 = glam_size(unvisited, 1)
                    _unvisited_use_dense_17846 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _unvisited_to_sparse_17866 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_17793_alt_17868, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_17793, _frontier_alt_17804, _unvisited_alt_17820, _unvisited_to_sparse_17866, _unvisited_use_dense_17846, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_2ed154c3bda84e829b1d4e871ab804e2(_unvisited_stored_17862, _unvisited_stored_17863, _unvisited_size_17864, _unvisited_size_17865, __frontier_17793_alt_17868, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_17793, _frontier_alt_17804, _unvisited_alt_17820, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_use_dense_17846, _unvisited_to_sparse_17866)
                    _unvisited_size_17864 = glam_release!(_unvisited_size_17864, glam_args)
                    _unvisited_size_17865 = glam_release!(_unvisited_size_17865, glam_args)
                    _unvisited_stored_17862 = glam_release!(_unvisited_stored_17862, glam_args)
                    _unvisited_stored_17863 = glam_release!(_unvisited_stored_17863, glam_args)
                    if _unvisited_to_sparse_17866[]
                        _unvisited_to_sparse_17866 = glam_release!(_unvisited_to_sparse_17866, glam_args)
                        _unvisited_alt_17820 = glam_release!(_unvisited_alt_17820, glam_args)
                        _unvisited_alt_17820 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                        (__frontier_17793_alt_17868, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_17793, _frontier_alt_17804, _unvisited_alt_17820, _unvisited_use_dense_17846, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_51ea0c2ac7f14fa6bc65d46b20fd338f(unvisited, __frontier_17793_alt_17868, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_17793, _frontier_alt_17804, _unvisited_use_dense_17846, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_alt_17820, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    else
                        _unvisited_to_sparse_17866 = glam_release!(_unvisited_to_sparse_17866, glam_args)
                    end
                else
                    (__frontier_17793_alt_17868, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_17793, _frontier_alt_17804, _unvisited_alt_17820, _unvisited_use_dense_17846, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_a29ed1d8a56b4088a866e9eca9901f76(_unvisited_alt_17820, frontier, __frontier_17793_alt_17868, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_17793, _frontier_alt_17804, _unvisited_use_dense_17846, G, H, W, bc_update, d, nS0, paths, unvisited, upd, finch_size(_unvisited_alt_17820, 0), finch_size(_unvisited_alt_17820, 1))
                end
            end
            _unvisited_in_dense_17823 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__frontier_17793_alt_17868, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_17793, _frontier_alt_17804, _unvisited_alt_17820, _unvisited_in_dense_17823, _unvisited_use_dense_17846, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_326353853fe949518cfb8fb03060075e(_unvisited_use_dense_17846, __frontier_17793_alt_17868, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_17793, _frontier_alt_17804, _unvisited_alt_17820, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_in_dense_17823)
            if _unvisited_use_dense_17846[]
                _unvisited_use_dense_17846 = glam_release!(_unvisited_use_dense_17846, glam_args)
                ___frontier_17793_alt_17868_size_17904 = glam_size(__frontier_17793_alt_17868, 0)
                ___frontier_17793_alt_17868_size_17905 = glam_size(__frontier_17793_alt_17868, 1)
                _frontier_stored_17906 = glam_dimension_size(frontier, 0)
                _unvisited_stored_17907 = glam_nnz(unvisited, _unvisited_nnz_count_17824, 0)
                _frontier_stored_17908 = glam_dimension_size(frontier, 1)
                _unvisited_stored_17911 = glam_nnz(unvisited, _unvisited_nnz_count_17824, 1)
                __frontier_17793_est_17912 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __frontier_17793_use_dense_17903 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_17793_alt_17868, __frontier_17793_use_dense_17903, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_17793, _frontier_alt_17804, _unvisited_alt_17820, _unvisited_in_dense_17823, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_5ee163657cb342fea3d028618d1f7525(_frontier_stored_17906, _unvisited_stored_17907, _frontier_stored_17908, _G_stored_17909, _G_stored_17910, _unvisited_stored_17911, ___frontier_17793_alt_17868_size_17904, ___frontier_17793_alt_17868_size_17905, __frontier_17793_alt_17868, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17924, _G_stored_17925, _frontier_17793, _frontier_alt_17804, _unvisited_alt_17820, _unvisited_in_dense_17823, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_17793_est_17912, __frontier_17793_use_dense_17903)
                ___frontier_17793_alt_17868_size_17904 = glam_release!(___frontier_17793_alt_17868_size_17904, glam_args)
                ___frontier_17793_alt_17868_size_17905 = glam_release!(___frontier_17793_alt_17868_size_17905, glam_args)
                __frontier_17793_est_17912 = glam_release!(__frontier_17793_est_17912, glam_args)
                _frontier_stored_17906 = glam_release!(_frontier_stored_17906, glam_args)
                _frontier_stored_17908 = glam_release!(_frontier_stored_17908, glam_args)
                _unvisited_stored_17907 = glam_release!(_unvisited_stored_17907, glam_args)
                _unvisited_stored_17911 = glam_release!(_unvisited_stored_17911, glam_args)
                if __frontier_17793_use_dense_17903[]
                    ___frontier_17793_alt_17868_nnz_count_17872 = glam_release!(___frontier_17793_alt_17868_nnz_count_17872, glam_args)
                    __frontier_17793_alt_17868 = glam_release!(__frontier_17793_alt_17868, glam_args)
                    __frontier_17793_alt_17868 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(frontier, 0), finch_size(G, 1), ))
                    ___frontier_17793_alt_17868_nnz_count_17872 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    ____frontier_17793_alt_17868_nnz_count_17872_local_21237 = Finch.Scalar{0, Int64}(0)
                    (__frontier_17793_alt_17868, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_17793, _frontier_alt_17804, _unvisited_alt_17820, _unvisited_in_dense_17823, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_17793_alt_17868_nnz_count_17872, ) = kernel_c3c95301753c40db84a93cf63dc2f844(frontier, G, unvisited, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_17793, _frontier_alt_17804, _unvisited_alt_17820, _unvisited_in_dense_17823, H, W, bc_update, d, nS0, paths, upd, __frontier_17793_alt_17868, ___frontier_17793_alt_17868_nnz_count_17872, ____frontier_17793_alt_17868_nnz_count_17872_local_21237, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                    ____frontier_17793_alt_17868_nnz_count_17872_local_21237 = glam_release!(____frontier_17793_alt_17868_nnz_count_17872_local_21237, glam_args)
                    __frontier_17793_use_dense_17903 = glam_release!(__frontier_17793_use_dense_17903, glam_args)
                    ___frontier_17793_alt_17868_stored_17913 = glam_nnz(__frontier_17793_alt_17868, ___frontier_17793_alt_17868_nnz_count_17872, 0)
                    ___frontier_17793_alt_17868_stored_17914 = glam_nnz(__frontier_17793_alt_17868, ___frontier_17793_alt_17868_nnz_count_17872, 1)
                    ___frontier_17793_alt_17868_size_17915 = glam_size(__frontier_17793_alt_17868, 0)
                    ___frontier_17793_alt_17868_size_17916 = glam_size(__frontier_17793_alt_17868, 1)
                    __frontier_17793_use_dense_17903 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_17793_to_sparse_17917 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_17793_alt_17868, __frontier_17793_to_sparse_17917, __frontier_17793_use_dense_17903, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_17793, _frontier_alt_17804, _unvisited_alt_17820, _unvisited_in_dense_17823, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_d2db28de0edc4b2f9feb7ced412104f2(___frontier_17793_alt_17868_stored_17913, ___frontier_17793_alt_17868_stored_17914, ___frontier_17793_alt_17868_size_17915, ___frontier_17793_alt_17868_size_17916, __frontier_17793_alt_17868, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_17793, _frontier_alt_17804, _unvisited_alt_17820, _unvisited_in_dense_17823, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_17793_use_dense_17903, __frontier_17793_to_sparse_17917)
                    ___frontier_17793_alt_17868_size_17915 = glam_release!(___frontier_17793_alt_17868_size_17915, glam_args)
                    ___frontier_17793_alt_17868_size_17916 = glam_release!(___frontier_17793_alt_17868_size_17916, glam_args)
                    ___frontier_17793_alt_17868_stored_17913 = glam_release!(___frontier_17793_alt_17868_stored_17913, glam_args)
                    ___frontier_17793_alt_17868_stored_17914 = glam_release!(___frontier_17793_alt_17868_stored_17914, glam_args)
                    if __frontier_17793_to_sparse_17917[]
                        __frontier_17793_to_sparse_17917 = glam_release!(__frontier_17793_to_sparse_17917, glam_args)
                        _frontier_17793 = glam_release!(_frontier_17793, glam_args)
                        _frontier_17793 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_17793_alt_17868, 0), finch_size(__frontier_17793_alt_17868, 1), ))
                        (__frontier_17793_alt_17868, __frontier_17793_use_dense_17903, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_17793, _frontier_alt_17804, _unvisited_alt_17820, _unvisited_in_dense_17823, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_b9f94a1719984e0f94d2417c438f02c3(__frontier_17793_alt_17868, __frontier_17793_use_dense_17903, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_alt_17804, _unvisited_alt_17820, _unvisited_in_dense_17823, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_17793, finch_size(__frontier_17793_alt_17868, 0), finch_size(__frontier_17793_alt_17868, 1))
                    else
                        __frontier_17793_to_sparse_17917 = glam_release!(__frontier_17793_to_sparse_17917, glam_args)
                    end
                else
                    _frontier_17793 = glam_release!(_frontier_17793, glam_args)
                    _frontier_17793 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(frontier, 0), finch_size(G, 1), ))
                    (__frontier_17793_alt_17868, __frontier_17793_use_dense_17903, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_17793, _frontier_alt_17804, _unvisited_alt_17820, _unvisited_in_dense_17823, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_bff6fed4b7d0426c9308cd4f1deaf9c0(frontier, G, unvisited, __frontier_17793_alt_17868, __frontier_17793_use_dense_17903, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_alt_17804, _unvisited_alt_17820, _unvisited_in_dense_17823, H, W, bc_update, d, nS0, paths, upd, _frontier_17793, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                end
                __frontier_17793_in_dense_17871 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_17793_alt_17868, __frontier_17793_in_dense_17871, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_17793, _frontier_alt_17804, _unvisited_alt_17820, _unvisited_in_dense_17823, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_562d7533353749e1a31d08299a52f015(__frontier_17793_use_dense_17903, __frontier_17793_alt_17868, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_17793, _frontier_alt_17804, _unvisited_alt_17820, _unvisited_in_dense_17823, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_17793_in_dense_17871)
                __frontier_17793_use_dense_17903 = glam_release!(__frontier_17793_use_dense_17903, glam_args)
            else
                _unvisited_use_dense_17846 = glam_release!(_unvisited_use_dense_17846, glam_args)
                ___frontier_17793_alt_17868_size_17919 = glam_size(__frontier_17793_alt_17868, 0)
                ___frontier_17793_alt_17868_size_17920 = glam_size(__frontier_17793_alt_17868, 1)
                _frontier_stored_17921 = glam_dimension_size(frontier, 0)
                __unvisited_alt_17820_stored_17922 = glam_dimension_size(_unvisited_alt_17820, 0)
                _frontier_stored_17923 = glam_dimension_size(frontier, 1)
                __unvisited_alt_17820_stored_17926 = glam_dimension_size(_unvisited_alt_17820, 1)
                __frontier_17793_est_17927 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __frontier_17793_use_dense_17918 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_17793_alt_17868, __frontier_17793_use_dense_17918, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_17793, _frontier_alt_17804, _unvisited_alt_17820, _unvisited_in_dense_17823, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_f4ac0d994c664a929746ff06aad6cae6(_frontier_stored_17921, __unvisited_alt_17820_stored_17922, _frontier_stored_17923, _G_stored_17924, _G_stored_17925, __unvisited_alt_17820_stored_17926, ___frontier_17793_alt_17868_size_17919, ___frontier_17793_alt_17868_size_17920, __frontier_17793_alt_17868, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _frontier_17793, _frontier_alt_17804, _unvisited_alt_17820, _unvisited_in_dense_17823, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_17793_est_17927, __frontier_17793_use_dense_17918)
                ___frontier_17793_alt_17868_size_17919 = glam_release!(___frontier_17793_alt_17868_size_17919, glam_args)
                ___frontier_17793_alt_17868_size_17920 = glam_release!(___frontier_17793_alt_17868_size_17920, glam_args)
                __frontier_17793_est_17927 = glam_release!(__frontier_17793_est_17927, glam_args)
                __unvisited_alt_17820_stored_17922 = glam_release!(__unvisited_alt_17820_stored_17922, glam_args)
                __unvisited_alt_17820_stored_17926 = glam_release!(__unvisited_alt_17820_stored_17926, glam_args)
                _frontier_stored_17921 = glam_release!(_frontier_stored_17921, glam_args)
                _frontier_stored_17923 = glam_release!(_frontier_stored_17923, glam_args)
                if __frontier_17793_use_dense_17918[]
                    ___frontier_17793_alt_17868_nnz_count_17872 = glam_release!(___frontier_17793_alt_17868_nnz_count_17872, glam_args)
                    __frontier_17793_alt_17868 = glam_release!(__frontier_17793_alt_17868, glam_args)
                    __frontier_17793_alt_17868 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(frontier, 0), finch_size(G, 1), ))
                    ___frontier_17793_alt_17868_nnz_count_17872 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    ____frontier_17793_alt_17868_nnz_count_17872_local_21714 = Finch.Scalar{0, Int64}(0)
                    (__frontier_17793_alt_17868, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_17793, _frontier_alt_17804, _unvisited_alt_17820, _unvisited_in_dense_17823, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_17793_alt_17868_nnz_count_17872, ) = kernel_ab480f6bfaf04329b0c4989585bc6fa1(frontier, G, _unvisited_alt_17820, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_17793, _frontier_alt_17804, _unvisited_in_dense_17823, H, W, bc_update, d, nS0, paths, unvisited, upd, __frontier_17793_alt_17868, ___frontier_17793_alt_17868_nnz_count_17872, ____frontier_17793_alt_17868_nnz_count_17872_local_21714, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                    ____frontier_17793_alt_17868_nnz_count_17872_local_21714 = glam_release!(____frontier_17793_alt_17868_nnz_count_17872_local_21714, glam_args)
                    __frontier_17793_use_dense_17918 = glam_release!(__frontier_17793_use_dense_17918, glam_args)
                    ___frontier_17793_alt_17868_stored_17928 = glam_nnz(__frontier_17793_alt_17868, ___frontier_17793_alt_17868_nnz_count_17872, 0)
                    ___frontier_17793_alt_17868_stored_17929 = glam_nnz(__frontier_17793_alt_17868, ___frontier_17793_alt_17868_nnz_count_17872, 1)
                    ___frontier_17793_alt_17868_size_17930 = glam_size(__frontier_17793_alt_17868, 0)
                    ___frontier_17793_alt_17868_size_17931 = glam_size(__frontier_17793_alt_17868, 1)
                    __frontier_17793_use_dense_17918 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_17793_to_sparse_17932 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_17793_alt_17868, __frontier_17793_to_sparse_17932, __frontier_17793_use_dense_17918, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_17793, _frontier_alt_17804, _unvisited_alt_17820, _unvisited_in_dense_17823, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_d2db28de0edc4b2f9feb7ced412104f2(___frontier_17793_alt_17868_stored_17928, ___frontier_17793_alt_17868_stored_17929, ___frontier_17793_alt_17868_size_17930, ___frontier_17793_alt_17868_size_17931, __frontier_17793_alt_17868, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_17793, _frontier_alt_17804, _unvisited_alt_17820, _unvisited_in_dense_17823, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_17793_use_dense_17918, __frontier_17793_to_sparse_17932)
                    ___frontier_17793_alt_17868_size_17930 = glam_release!(___frontier_17793_alt_17868_size_17930, glam_args)
                    ___frontier_17793_alt_17868_size_17931 = glam_release!(___frontier_17793_alt_17868_size_17931, glam_args)
                    ___frontier_17793_alt_17868_stored_17928 = glam_release!(___frontier_17793_alt_17868_stored_17928, glam_args)
                    ___frontier_17793_alt_17868_stored_17929 = glam_release!(___frontier_17793_alt_17868_stored_17929, glam_args)
                    if __frontier_17793_to_sparse_17932[]
                        __frontier_17793_to_sparse_17932 = glam_release!(__frontier_17793_to_sparse_17932, glam_args)
                        _frontier_17793 = glam_release!(_frontier_17793, glam_args)
                        _frontier_17793 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_17793_alt_17868, 0), finch_size(__frontier_17793_alt_17868, 1), ))
                        (__frontier_17793_alt_17868, __frontier_17793_use_dense_17918, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_17793, _frontier_alt_17804, _unvisited_alt_17820, _unvisited_in_dense_17823, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_b9f94a1719984e0f94d2417c438f02c3(__frontier_17793_alt_17868, __frontier_17793_use_dense_17918, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_alt_17804, _unvisited_alt_17820, _unvisited_in_dense_17823, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_17793, finch_size(__frontier_17793_alt_17868, 0), finch_size(__frontier_17793_alt_17868, 1))
                    else
                        __frontier_17793_to_sparse_17932 = glam_release!(__frontier_17793_to_sparse_17932, glam_args)
                    end
                else
                    _frontier_17793 = glam_release!(_frontier_17793, glam_args)
                    _frontier_17793 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(frontier, 0), finch_size(G, 1), ))
                    (__frontier_17793_alt_17868, __frontier_17793_use_dense_17918, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_17793, _frontier_alt_17804, _unvisited_alt_17820, _unvisited_in_dense_17823, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_03a96338442f46dd87086ddac5cb965f(frontier, G, _unvisited_alt_17820, __frontier_17793_alt_17868, __frontier_17793_use_dense_17918, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_alt_17804, _unvisited_in_dense_17823, H, W, bc_update, d, nS0, paths, unvisited, upd, _frontier_17793, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                end
                __frontier_17793_in_dense_17871 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_17793_alt_17868, __frontier_17793_in_dense_17871, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_17793, _frontier_alt_17804, _unvisited_alt_17820, _unvisited_in_dense_17823, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_562d7533353749e1a31d08299a52f015(__frontier_17793_use_dense_17918, __frontier_17793_alt_17868, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_17793, _frontier_alt_17804, _unvisited_alt_17820, _unvisited_in_dense_17823, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_17793_in_dense_17871)
                __frontier_17793_use_dense_17918 = glam_release!(__frontier_17793_use_dense_17918, glam_args)
            end
        end
        __frontier_alt_17804_size_17810 = glam_size(_frontier_alt_17804, 0)
        __frontier_alt_17804_size_17811 = glam_size(_frontier_alt_17804, 1)
        if __frontier_17793_in_dense_17871[]
            __frontier_17793_stored_17812 = glam_nnz(__frontier_17793_alt_17868, ___frontier_17793_alt_17868_nnz_count_17872, 0)
            __frontier_17793_stored_17813 = glam_nnz(__frontier_17793_alt_17868, ___frontier_17793_alt_17868_nnz_count_17872, 1)
            _frontier_est_17814 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _frontier_use_dense_17809 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__frontier_17793_alt_17868, __frontier_17793_in_dense_17871, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_17793, _frontier_alt_17804, _frontier_use_dense_17809, _unvisited_alt_17820, _unvisited_in_dense_17823, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_c212303b51fd4e10966d7eacb7217123(__frontier_17793_stored_17812, __frontier_17793_stored_17813, __frontier_alt_17804_size_17810, __frontier_alt_17804_size_17811, __frontier_17793_alt_17868, __frontier_17793_in_dense_17871, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_17793, _frontier_alt_17804, _unvisited_alt_17820, _unvisited_in_dense_17823, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_est_17814, _frontier_use_dense_17809)
            __frontier_17793_stored_17812 = glam_release!(__frontier_17793_stored_17812, glam_args)
            __frontier_17793_stored_17813 = glam_release!(__frontier_17793_stored_17813, glam_args)
            __frontier_alt_17804_size_17810 = glam_release!(__frontier_alt_17804_size_17810, glam_args)
            __frontier_alt_17804_size_17811 = glam_release!(__frontier_alt_17804_size_17811, glam_args)
            _frontier_est_17814 = glam_release!(_frontier_est_17814, glam_args)
            if _frontier_use_dense_17809[]
                __frontier_alt_17804_nnz_count_17808 = glam_release!(__frontier_alt_17804_nnz_count_17808, glam_args)
                _frontier_alt_17804 = glam_release!(_frontier_alt_17804, glam_args)
                _frontier_alt_17804 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__frontier_17793_alt_17868, 0), finch_size(__frontier_17793_alt_17868, 1), ))
                __frontier_alt_17804_nnz_count_17808 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___frontier_alt_17804_nnz_count_17808_local_22265 = Finch.Scalar{0, Int64}(0)
                (__frontier_17793_alt_17868, __frontier_17793_in_dense_17871, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_17793, _frontier_alt_17804, _unvisited_alt_17820, _unvisited_in_dense_17823, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_alt_17804_nnz_count_17808, ) = kernel_e8ee12337e0e43e9b9a010ac4be393c8(__frontier_17793_alt_17868, __frontier_17793_in_dense_17871, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_17793, _unvisited_alt_17820, _unvisited_in_dense_17823, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_alt_17804, __frontier_alt_17804_nnz_count_17808, ___frontier_alt_17804_nnz_count_17808_local_22265, finch_size(__frontier_17793_alt_17868, 0), finch_size(__frontier_17793_alt_17868, 1))
                ___frontier_alt_17804_nnz_count_17808_local_22265 = glam_release!(___frontier_alt_17804_nnz_count_17808_local_22265, glam_args)
                _frontier_use_dense_17809 = glam_release!(_frontier_use_dense_17809, glam_args)
                __frontier_alt_17804_stored_17815 = glam_nnz(_frontier_alt_17804, __frontier_alt_17804_nnz_count_17808, 0)
                __frontier_alt_17804_stored_17816 = glam_nnz(_frontier_alt_17804, __frontier_alt_17804_nnz_count_17808, 1)
                __frontier_alt_17804_size_17817 = glam_size(_frontier_alt_17804, 0)
                __frontier_alt_17804_size_17818 = glam_size(_frontier_alt_17804, 1)
                _frontier_use_dense_17809 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _frontier_to_sparse_17819 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_17793_alt_17868, __frontier_17793_in_dense_17871, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_17793, _frontier_alt_17804, _frontier_to_sparse_17819, _frontier_use_dense_17809, _unvisited_alt_17820, _unvisited_in_dense_17823, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_47f7d19e19224d748cdb937214be4c14(__frontier_alt_17804_stored_17815, __frontier_alt_17804_stored_17816, __frontier_alt_17804_size_17817, __frontier_alt_17804_size_17818, __frontier_17793_alt_17868, __frontier_17793_in_dense_17871, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_17793, _frontier_alt_17804, _unvisited_alt_17820, _unvisited_in_dense_17823, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_use_dense_17809, _frontier_to_sparse_17819)
                __frontier_alt_17804_size_17817 = glam_release!(__frontier_alt_17804_size_17817, glam_args)
                __frontier_alt_17804_size_17818 = glam_release!(__frontier_alt_17804_size_17818, glam_args)
                __frontier_alt_17804_stored_17815 = glam_release!(__frontier_alt_17804_stored_17815, glam_args)
                __frontier_alt_17804_stored_17816 = glam_release!(__frontier_alt_17804_stored_17816, glam_args)
                if _frontier_to_sparse_17819[]
                    _frontier_to_sparse_17819 = glam_release!(_frontier_to_sparse_17819, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_17793_alt_17868, 0), finch_size(__frontier_17793_alt_17868, 1), ))
                    (__frontier_17793_alt_17868, __frontier_17793_in_dense_17871, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_17793, _frontier_alt_17804, _frontier_use_dense_17809, _unvisited_alt_17820, _unvisited_in_dense_17823, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_5aacf3d87e514d91bbae4ffe84072ea6(__frontier_17793_alt_17868, __frontier_17793_in_dense_17871, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_17793, _frontier_alt_17804, _frontier_use_dense_17809, _unvisited_alt_17820, _unvisited_in_dense_17823, G, H, W, bc_update, d, nS0, paths, unvisited, upd, frontier, finch_size(__frontier_17793_alt_17868, 0), finch_size(__frontier_17793_alt_17868, 1))
                else
                    _frontier_to_sparse_17819 = glam_release!(_frontier_to_sparse_17819, glam_args)
                end
            else
                frontier = glam_release!(frontier, glam_args)
                frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_17793_alt_17868, 0), finch_size(__frontier_17793_alt_17868, 1), ))
                (__frontier_17793_alt_17868, __frontier_17793_in_dense_17871, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_17793, _frontier_alt_17804, _frontier_use_dense_17809, _unvisited_alt_17820, _unvisited_in_dense_17823, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_5aacf3d87e514d91bbae4ffe84072ea6(__frontier_17793_alt_17868, __frontier_17793_in_dense_17871, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_17793, _frontier_alt_17804, _frontier_use_dense_17809, _unvisited_alt_17820, _unvisited_in_dense_17823, G, H, W, bc_update, d, nS0, paths, unvisited, upd, frontier, finch_size(__frontier_17793_alt_17868, 0), finch_size(__frontier_17793_alt_17868, 1))
            end
        else
            __frontier_17793_stored_17812 = glam_dimension_size(_frontier_17793, 0)
            __frontier_17793_stored_17813 = glam_dimension_size(_frontier_17793, 1)
            _frontier_est_17814 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _frontier_use_dense_17809 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__frontier_17793_alt_17868, __frontier_17793_in_dense_17871, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_17793, _frontier_alt_17804, _frontier_use_dense_17809, _unvisited_alt_17820, _unvisited_in_dense_17823, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_c212303b51fd4e10966d7eacb7217123(__frontier_17793_stored_17812, __frontier_17793_stored_17813, __frontier_alt_17804_size_17810, __frontier_alt_17804_size_17811, __frontier_17793_alt_17868, __frontier_17793_in_dense_17871, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_17793, _frontier_alt_17804, _unvisited_alt_17820, _unvisited_in_dense_17823, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_est_17814, _frontier_use_dense_17809)
            __frontier_17793_stored_17812 = glam_release!(__frontier_17793_stored_17812, glam_args)
            __frontier_17793_stored_17813 = glam_release!(__frontier_17793_stored_17813, glam_args)
            __frontier_alt_17804_size_17810 = glam_release!(__frontier_alt_17804_size_17810, glam_args)
            __frontier_alt_17804_size_17811 = glam_release!(__frontier_alt_17804_size_17811, glam_args)
            _frontier_est_17814 = glam_release!(_frontier_est_17814, glam_args)
            if _frontier_use_dense_17809[]
                __frontier_alt_17804_nnz_count_17808 = glam_release!(__frontier_alt_17804_nnz_count_17808, glam_args)
                _frontier_alt_17804 = glam_release!(_frontier_alt_17804, glam_args)
                _frontier_alt_17804 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_frontier_17793, 0), finch_size(_frontier_17793, 1), ))
                __frontier_alt_17804_nnz_count_17808 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___frontier_alt_17804_nnz_count_17808_local_22669 = Finch.Scalar{0, Int64}(0)
                (__frontier_17793_alt_17868, __frontier_17793_in_dense_17871, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_17793, _frontier_alt_17804, _unvisited_alt_17820, _unvisited_in_dense_17823, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_alt_17804_nnz_count_17808, ) = kernel_751cd8174cdd4bf2bb283ccf74f45bbd(_frontier_17793, __frontier_17793_alt_17868, __frontier_17793_in_dense_17871, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _unvisited_alt_17820, _unvisited_in_dense_17823, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_alt_17804, __frontier_alt_17804_nnz_count_17808, ___frontier_alt_17804_nnz_count_17808_local_22669, finch_size(_frontier_17793, 0), finch_size(_frontier_17793, 1))
                ___frontier_alt_17804_nnz_count_17808_local_22669 = glam_release!(___frontier_alt_17804_nnz_count_17808_local_22669, glam_args)
                _frontier_use_dense_17809 = glam_release!(_frontier_use_dense_17809, glam_args)
                __frontier_alt_17804_stored_17815 = glam_nnz(_frontier_alt_17804, __frontier_alt_17804_nnz_count_17808, 0)
                __frontier_alt_17804_stored_17816 = glam_nnz(_frontier_alt_17804, __frontier_alt_17804_nnz_count_17808, 1)
                __frontier_alt_17804_size_17817 = glam_size(_frontier_alt_17804, 0)
                __frontier_alt_17804_size_17818 = glam_size(_frontier_alt_17804, 1)
                _frontier_use_dense_17809 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _frontier_to_sparse_17819 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_17793_alt_17868, __frontier_17793_in_dense_17871, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_17793, _frontier_alt_17804, _frontier_to_sparse_17819, _frontier_use_dense_17809, _unvisited_alt_17820, _unvisited_in_dense_17823, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_47f7d19e19224d748cdb937214be4c14(__frontier_alt_17804_stored_17815, __frontier_alt_17804_stored_17816, __frontier_alt_17804_size_17817, __frontier_alt_17804_size_17818, __frontier_17793_alt_17868, __frontier_17793_in_dense_17871, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_17793, _frontier_alt_17804, _unvisited_alt_17820, _unvisited_in_dense_17823, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_use_dense_17809, _frontier_to_sparse_17819)
                __frontier_alt_17804_size_17817 = glam_release!(__frontier_alt_17804_size_17817, glam_args)
                __frontier_alt_17804_size_17818 = glam_release!(__frontier_alt_17804_size_17818, glam_args)
                __frontier_alt_17804_stored_17815 = glam_release!(__frontier_alt_17804_stored_17815, glam_args)
                __frontier_alt_17804_stored_17816 = glam_release!(__frontier_alt_17804_stored_17816, glam_args)
                if _frontier_to_sparse_17819[]
                    _frontier_to_sparse_17819 = glam_release!(_frontier_to_sparse_17819, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_alt_17804, 0), finch_size(_frontier_alt_17804, 1), ))
                    (__frontier_17793_alt_17868, __frontier_17793_in_dense_17871, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_17793, _frontier_alt_17804, _frontier_use_dense_17809, _unvisited_alt_17820, _unvisited_in_dense_17823, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_27bc93a61f1c4d728b2328d89e6a0aab(_frontier_alt_17804, __frontier_17793_alt_17868, __frontier_17793_in_dense_17871, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_17793, _frontier_use_dense_17809, _unvisited_alt_17820, _unvisited_in_dense_17823, G, H, W, bc_update, d, nS0, paths, unvisited, upd, frontier, finch_size(_frontier_alt_17804, 0), finch_size(_frontier_alt_17804, 1))
                else
                    _frontier_to_sparse_17819 = glam_release!(_frontier_to_sparse_17819, glam_args)
                end
            else
                frontier = glam_release!(frontier, glam_args)
                frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_17793, 0), finch_size(_frontier_17793, 1), ))
                (__frontier_17793_alt_17868, __frontier_17793_in_dense_17871, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_17793, _frontier_alt_17804, _frontier_use_dense_17809, _unvisited_alt_17820, _unvisited_in_dense_17823, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_aa316cdef4684477adb94001e8dd0a66(_frontier_17793, __frontier_17793_alt_17868, __frontier_17793_in_dense_17871, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_alt_17804, _frontier_use_dense_17809, _unvisited_alt_17820, _unvisited_in_dense_17823, G, H, W, bc_update, d, nS0, paths, unvisited, upd, frontier, finch_size(_frontier_17793, 0), finch_size(_frontier_17793, 1))
            end
        end
        _frontier_in_dense_17807 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (__frontier_17793_alt_17868, __frontier_17793_in_dense_17871, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_17793, _frontier_alt_17804, _frontier_in_dense_17807, _frontier_use_dense_17809, _unvisited_alt_17820, _unvisited_in_dense_17823, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_48ff57c8e11b4dc79c47c3978cdf5dae(_frontier_use_dense_17809, __frontier_17793_alt_17868, __frontier_17793_in_dense_17871, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_17793, _frontier_alt_17804, _unvisited_alt_17820, _unvisited_in_dense_17823, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_in_dense_17807)
        if _frontier_use_dense_17809[]
            _frontier_use_dense_17809 = glam_release!(_frontier_use_dense_17809, glam_args)
            nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _nonempty_local_22990 = Finch.Scalar{false, Bool}(false)
            (__frontier_17793_alt_17868, __frontier_17793_in_dense_17871, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_17793, _frontier_alt_17804, _frontier_in_dense_17807, _unvisited_alt_17820, _unvisited_in_dense_17823, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, ) = kernel_b5683bef5596400ba9ed139e72f4a8c0(_frontier_alt_17804, __frontier_17793_alt_17868, __frontier_17793_in_dense_17871, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_17793, _frontier_in_dense_17807, _unvisited_alt_17820, _unvisited_in_dense_17823, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, nonempty, _nonempty_local_22990, finch_size(_frontier_alt_17804, 0), finch_size(_frontier_alt_17804, 1))
            _nonempty_local_22990 = glam_release!(_nonempty_local_22990, glam_args)
        else
            _frontier_use_dense_17809 = glam_release!(_frontier_use_dense_17809, glam_args)
            nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _nonempty_local_23072 = Finch.Scalar{false, Bool}(false)
            (__frontier_17793_alt_17868, __frontier_17793_in_dense_17871, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_17793, _frontier_alt_17804, _frontier_in_dense_17807, _unvisited_alt_17820, _unvisited_in_dense_17823, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, ) = kernel_4400a475ba9f446cbd02809550aa8dd6(frontier, __frontier_17793_alt_17868, __frontier_17793_in_dense_17871, _G_stored_17879, _G_stored_17880, _G_stored_17894, _G_stored_17895, _G_stored_17909, _G_stored_17910, _G_stored_17924, _G_stored_17925, _frontier_17793, _frontier_alt_17804, _frontier_in_dense_17807, _unvisited_alt_17820, _unvisited_in_dense_17823, G, H, W, bc_update, d, nS0, paths, unvisited, upd, nonempty, _nonempty_local_23072, finch_size(frontier, 0), finch_size(frontier, 1))
            _nonempty_local_23072 = glam_release!(_nonempty_local_23072, glam_args)
        end
    end
    nonempty = glam_release!(nonempty, glam_args)
    ___frontier_17793_alt_17868_nnz_count_17872 = glam_release!(___frontier_17793_alt_17868_nnz_count_17872, glam_args)
    __frontier_17793_alt_17868 = glam_release!(__frontier_17793_alt_17868, glam_args)
    __frontier_alt_17804_nnz_count_17808 = glam_release!(__frontier_alt_17804_nnz_count_17808, glam_args)
    _G_stored_17879 = glam_release!(_G_stored_17879, glam_args)
    _G_stored_17880 = glam_release!(_G_stored_17880, glam_args)
    _G_stored_17894 = glam_release!(_G_stored_17894, glam_args)
    _G_stored_17895 = glam_release!(_G_stored_17895, glam_args)
    _G_stored_17909 = glam_release!(_G_stored_17909, glam_args)
    _G_stored_17910 = glam_release!(_G_stored_17910, glam_args)
    _G_stored_17924 = glam_release!(_G_stored_17924, glam_args)
    _G_stored_17925 = glam_release!(_G_stored_17925, glam_args)
    _frontier_17793 = glam_release!(_frontier_17793, glam_args)
    _frontier_alt_17804 = glam_release!(_frontier_alt_17804, glam_args)
    _unvisited_alt_17820 = glam_release!(_unvisited_alt_17820, glam_args)
    _unvisited_nnz_count_17824 = glam_release!(_unvisited_nnz_count_17824, glam_args)
    frontier = glam_release!(frontier, glam_args)
    unvisited = glam_release!(unvisited, glam_args)
    if _frontier_in_dense_17807[]
        _frontier_in_dense_17807 = glam_release!(_frontier_in_dense_17807, glam_args)
    else
        _frontier_in_dense_17807 = glam_release!(_frontier_in_dense_17807, glam_args)
    end
    _unvisited_in_alt_17867 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__frontier_17793_in_dense_17871, _unvisited_in_alt_17867, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_1a072d96e17b44faa2eac48b6511a383(_unvisited_in_dense_17823, __frontier_17793_in_dense_17871, G, H, W, bc_update, d, nS0, paths, upd, _unvisited_in_alt_17867)
    _unvisited_in_dense_17823 = glam_release!(_unvisited_in_dense_17823, glam_args)
    if _unvisited_in_alt_17867[]
        _unvisited_in_alt_17867 = glam_release!(_unvisited_in_alt_17867, glam_args)
    else
        _unvisited_in_alt_17867 = glam_release!(_unvisited_in_alt_17867, glam_args)
    end
    if __frontier_17793_in_dense_17871[]
        __frontier_17793_in_dense_17871 = glam_release!(__frontier_17793_in_dense_17871, glam_args)
    else
        __frontier_17793_in_dense_17871 = glam_release!(__frontier_17793_in_dense_17871, glam_args)
    end
    _condition_17801 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_condition_17801, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_e05cd95acb734a9c9715f43b8d176f0d(bc_update, d, G, H, W, nS0, paths, upd, _condition_17801, finch_size(bc_update, 0), finch_size(bc_update, 1))
    _init_arg_17934 = glam_size(W, 0)
    _init_arg_17935 = glam_size(W, 1)
    _W_alt_17933 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, glam_buffer(fill(Float64(0.0), Int(_init_arg_17934[]) * Int(_init_arg_17935[])))), Int(_init_arg_17935[])), Int(_init_arg_17934[])))
    _init_arg_17934 = glam_release!(_init_arg_17934, glam_args)
    _init_arg_17935 = glam_release!(_init_arg_17935, glam_args)
    __W_alt_17933_nnz_count_17937 = Finch.Tensor(Finch.ElementLevel(0, glam_buffer(fill(Int64(0), 1))))
    __W_alt_17933_nnz_count_17937 = glam_release!(__W_alt_17933_nnz_count_17937, glam_args)
    _W_in_dense_17936 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_W_alt_17933, _W_in_dense_17936, _condition_17801, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_07ebf85060d04f34ac805c6a34d9917e(_W_alt_17933, _condition_17801, G, H, W, bc_update, d, nS0, paths, upd, _W_in_dense_17936)
    _init_arg_17950 = glam_size(upd, 0)
    _init_arg_17951 = glam_size(upd, 1)
    _upd_alt_17949 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, glam_buffer(fill(Float64(0.0), Int(_init_arg_17950[]) * Int(_init_arg_17951[])))), Int(_init_arg_17951[])), Int(_init_arg_17950[])))
    _init_arg_17950 = glam_release!(_init_arg_17950, glam_args)
    _init_arg_17951 = glam_release!(_init_arg_17951, glam_args)
    __upd_alt_17949_nnz_count_17953 = Finch.Tensor(Finch.ElementLevel(0, glam_buffer(fill(Int64(0), 1))))
    __upd_alt_17949_nnz_count_17953 = glam_release!(__upd_alt_17949_nnz_count_17953, glam_args)
    _upd_in_dense_17952 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_W_alt_17933, _W_in_dense_17936, _condition_17801, _upd_alt_17949, _upd_in_dense_17952, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_5f9b0e906516405c9a2eca11e69cdb30(_W_alt_17933, _W_in_dense_17936, _condition_17801, _upd_alt_17949, G, H, W, bc_update, d, nS0, paths, upd, _upd_in_dense_17952)
    while _condition_17801[]
        _condition_17801 = glam_release!(_condition_17801, glam_args)
        _H_size_17788 = glam_size(H, 1)
        _W_in_dense_17936 = glam_release!(_W_in_dense_17936, glam_args)
        _upd_in_dense_17952 = glam_release!(_upd_in_dense_17952, glam_args)
        _H_size_17789 = glam_size(H, 2)
        _H_slice_17787 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, glam_buffer(fill(Bool(false), 0))), Int(_H_size_17789[]), glam_index_buffer(zeros(Int64, Int(_H_size_17788[]) + 1)), glam_index_buffer(Int64[])), Int(_H_size_17788[])))
        _init_arg_17802 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        __init_arg_17802_local_23272 = Finch.Scalar{0, Int64}(0)
        (_H_size_17788, _H_size_17789, _H_slice_17787, _W_alt_17933, _upd_alt_17949, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_2ef8269ce4d9442993c965c87cffef50(d, _H_slice_17787, H, _H_size_17788, _H_size_17789, _W_alt_17933, _upd_alt_17949, G, W, bc_update, nS0, paths, upd, _init_arg_17802, __init_arg_17802_local_23272, finch_size(H, 1), finch_size(H, 2))
        __init_arg_17802_local_23272 = glam_release!(__init_arg_17802_local_23272, glam_args)
        _init_arg_17802 = glam_release!(_init_arg_17802, glam_args)
        __W_alt_17933_size_17939 = glam_size(_W_alt_17933, 0)
        __W_alt_17933_size_17940 = glam_size(_W_alt_17933, 1)
        __H_slice_17787_stored_17941 = glam_dimension_size(_H_slice_17787, 0)
        __H_slice_17787_stored_17942 = glam_dimension_size(_H_slice_17787, 1)
        _W_est_17943 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _W_use_dense_17938 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_H_size_17788, _H_size_17789, _H_slice_17787, _W_alt_17933, _W_use_dense_17938, _upd_alt_17949, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_bb2096c5875449d2884265cfd11efd72(__H_slice_17787_stored_17941, __H_slice_17787_stored_17942, __W_alt_17933_size_17939, __W_alt_17933_size_17940, _H_size_17788, _H_size_17789, _H_slice_17787, _W_alt_17933, _upd_alt_17949, G, H, W, bc_update, d, nS0, paths, upd, _W_est_17943, _W_use_dense_17938)
        __H_slice_17787_stored_17941 = glam_release!(__H_slice_17787_stored_17941, glam_args)
        __H_slice_17787_stored_17942 = glam_release!(__H_slice_17787_stored_17942, glam_args)
        __W_alt_17933_size_17939 = glam_release!(__W_alt_17933_size_17939, glam_args)
        __W_alt_17933_size_17940 = glam_release!(__W_alt_17933_size_17940, glam_args)
        _W_est_17943 = glam_release!(_W_est_17943, glam_args)
        if _W_use_dense_17938[]
            _W_alt_17933 = glam_release!(_W_alt_17933, glam_args)
            _W_alt_17933 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_H_slice_17787, 0), finch_size(_H_slice_17787, 1), ))
            __W_alt_17933_nnz_count_17937 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            ___W_alt_17933_nnz_count_17937_local_23381 = Finch.Scalar{0, Int64}(0)
            (_H_size_17788, _H_size_17789, _W_alt_17933, _upd_alt_17949, G, H, W, bc_update, d, nS0, paths, upd, __W_alt_17933_nnz_count_17937, ) = kernel_2a4ed684ab03410fa9dbe7b0122594f5(_H_slice_17787, bc_update, paths, _H_size_17788, _H_size_17789, _upd_alt_17949, G, H, W, d, nS0, upd, _W_alt_17933, __W_alt_17933_nnz_count_17937, ___W_alt_17933_nnz_count_17937_local_23381, finch_size(_H_slice_17787, 0), finch_size(_H_slice_17787, 1))
            ___W_alt_17933_nnz_count_17937_local_23381 = glam_release!(___W_alt_17933_nnz_count_17937_local_23381, glam_args)
            _H_slice_17787 = glam_release!(_H_slice_17787, glam_args)
            _W_use_dense_17938 = glam_release!(_W_use_dense_17938, glam_args)
            __W_alt_17933_stored_17944 = glam_nnz(_W_alt_17933, __W_alt_17933_nnz_count_17937, 0)
            __W_alt_17933_stored_17945 = glam_nnz(_W_alt_17933, __W_alt_17933_nnz_count_17937, 1)
            __W_alt_17933_nnz_count_17937 = glam_release!(__W_alt_17933_nnz_count_17937, glam_args)
            __W_alt_17933_size_17946 = glam_size(_W_alt_17933, 0)
            __W_alt_17933_size_17947 = glam_size(_W_alt_17933, 1)
            _W_use_dense_17938 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _W_to_sparse_17948 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_H_size_17788, _H_size_17789, _W_alt_17933, _W_to_sparse_17948, _W_use_dense_17938, _upd_alt_17949, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_50c113e4ac3c49ce9f3e0c0d861f7798(__W_alt_17933_stored_17944, __W_alt_17933_stored_17945, __W_alt_17933_size_17946, __W_alt_17933_size_17947, _H_size_17788, _H_size_17789, _W_alt_17933, _upd_alt_17949, G, H, W, bc_update, d, nS0, paths, upd, _W_use_dense_17938, _W_to_sparse_17948)
            __W_alt_17933_size_17946 = glam_release!(__W_alt_17933_size_17946, glam_args)
            __W_alt_17933_size_17947 = glam_release!(__W_alt_17933_size_17947, glam_args)
            __W_alt_17933_stored_17944 = glam_release!(__W_alt_17933_stored_17944, glam_args)
            __W_alt_17933_stored_17945 = glam_release!(__W_alt_17933_stored_17945, glam_args)
            if _W_to_sparse_17948[]
                _W_to_sparse_17948 = glam_release!(_W_to_sparse_17948, glam_args)
                W = glam_release!(W, glam_args)
                W = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_W_alt_17933, 0), finch_size(_W_alt_17933, 1), ))
                (_H_size_17788, _H_size_17789, _W_alt_17933, _W_use_dense_17938, _upd_alt_17949, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_e9032885b7c3406e93a9fbbe9d98fdb0(_W_alt_17933, _H_size_17788, _H_size_17789, _W_use_dense_17938, _upd_alt_17949, G, H, bc_update, d, nS0, paths, upd, W, finch_size(_W_alt_17933, 0), finch_size(_W_alt_17933, 1))
            else
                _W_to_sparse_17948 = glam_release!(_W_to_sparse_17948, glam_args)
            end
        else
            W = glam_release!(W, glam_args)
            W = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_H_slice_17787, 0), finch_size(_H_slice_17787, 1), ))
            (_H_size_17788, _H_size_17789, _W_alt_17933, _W_use_dense_17938, _upd_alt_17949, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_00f0d2c275b242e7bc86e3918c4ddfb5(_H_slice_17787, bc_update, paths, _H_size_17788, _H_size_17789, _W_alt_17933, _W_use_dense_17938, _upd_alt_17949, G, H, d, nS0, upd, W, finch_size(_H_slice_17787, 0), finch_size(_H_slice_17787, 1))
            _H_slice_17787 = glam_release!(_H_slice_17787, glam_args)
        end
        _W_in_dense_17936 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_H_size_17788, _H_size_17789, _W_alt_17933, _W_in_dense_17936, _W_use_dense_17938, _upd_alt_17949, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_263e06ec2b7942e78bf596a88edd7196(_W_use_dense_17938, _H_size_17788, _H_size_17789, _W_alt_17933, _upd_alt_17949, G, H, W, bc_update, d, nS0, paths, upd, _W_in_dense_17936)
        _H_slice_17790 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}(Finch.ElementLevel(false, glam_buffer(fill(Bool(false), 0))), Int(_H_size_17789[]), glam_index_buffer(zeros(Int64, Int(_H_size_17788[]) + 1)), glam_index_buffer(Int64[])), Int(_H_size_17788[])))
        _H_size_17788 = glam_release!(_H_size_17788, glam_args)
        _H_size_17789 = glam_release!(_H_size_17789, glam_args)
        _init_arg_17803 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        __init_arg_17803_local_23625 = Finch.Scalar{0, Int64}(0)
        (_H_slice_17790, _W_alt_17933, _W_in_dense_17936, _W_use_dense_17938, _upd_alt_17949, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_524e1e5d2a4e42ba9309847aea196d16(d, _H_slice_17790, H, _W_alt_17933, _W_in_dense_17936, _W_use_dense_17938, _upd_alt_17949, G, W, bc_update, nS0, paths, upd, _init_arg_17803, __init_arg_17803_local_23625, finch_size(H, 1), finch_size(H, 2))
        __init_arg_17803_local_23625 = glam_release!(__init_arg_17803_local_23625, glam_args)
        _init_arg_17803 = glam_release!(_init_arg_17803, glam_args)
        if _W_use_dense_17938[]
            _W_use_dense_17938 = glam_release!(_W_use_dense_17938, glam_args)
            __upd_alt_17949_size_17955 = glam_size(_upd_alt_17949, 0)
            __upd_alt_17949_size_17956 = glam_size(_upd_alt_17949, 1)
            __H_slice_17790_stored_17957 = glam_dimension_size(_H_slice_17790, 0)
            __H_slice_17790_stored_17958 = glam_dimension_size(_H_slice_17790, 1)
            _upd_est_17959 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _upd_use_dense_17954 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_H_slice_17790, _W_alt_17933, _W_in_dense_17936, _upd_alt_17949, _upd_use_dense_17954, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_0df9039b155b4b86b3d0ffe8abb8bb8a(__H_slice_17790_stored_17957, __H_slice_17790_stored_17958, __upd_alt_17949_size_17955, __upd_alt_17949_size_17956, _H_slice_17790, _W_alt_17933, _W_in_dense_17936, _upd_alt_17949, G, H, W, bc_update, d, nS0, paths, upd, _upd_est_17959, _upd_use_dense_17954)
            __H_slice_17790_stored_17957 = glam_release!(__H_slice_17790_stored_17957, glam_args)
            __H_slice_17790_stored_17958 = glam_release!(__H_slice_17790_stored_17958, glam_args)
            __upd_alt_17949_size_17955 = glam_release!(__upd_alt_17949_size_17955, glam_args)
            __upd_alt_17949_size_17956 = glam_release!(__upd_alt_17949_size_17956, glam_args)
            _upd_est_17959 = glam_release!(_upd_est_17959, glam_args)
            if _upd_use_dense_17954[]
                _upd_alt_17949 = glam_release!(_upd_alt_17949, glam_args)
                _upd_alt_17949 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_H_slice_17790, 0), finch_size(_H_slice_17790, 1), ))
                __upd_alt_17949_nnz_count_17953 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___upd_alt_17949_nnz_count_17953_local_23733 = Finch.Scalar{0, Int64}(0)
                (_W_alt_17933, _W_in_dense_17936, _upd_alt_17949, G, H, W, bc_update, d, nS0, paths, upd, __upd_alt_17949_nnz_count_17953, ) = kernel_1ea959fb94e043549a022174e3c7c0d9(_H_slice_17790, G, _W_alt_17933, _W_in_dense_17936, H, W, bc_update, d, nS0, paths, upd, _upd_alt_17949, __upd_alt_17949_nnz_count_17953, ___upd_alt_17949_nnz_count_17953_local_23733, finch_size(_H_slice_17790, 0), finch_size(_H_slice_17790, 1), finch_size(G, 1))
                ___upd_alt_17949_nnz_count_17953_local_23733 = glam_release!(___upd_alt_17949_nnz_count_17953_local_23733, glam_args)
                _H_slice_17790 = glam_release!(_H_slice_17790, glam_args)
                _upd_use_dense_17954 = glam_release!(_upd_use_dense_17954, glam_args)
                __upd_alt_17949_stored_17960 = glam_nnz(_upd_alt_17949, __upd_alt_17949_nnz_count_17953, 0)
                __upd_alt_17949_stored_17961 = glam_nnz(_upd_alt_17949, __upd_alt_17949_nnz_count_17953, 1)
                __upd_alt_17949_nnz_count_17953 = glam_release!(__upd_alt_17949_nnz_count_17953, glam_args)
                __upd_alt_17949_size_17962 = glam_size(_upd_alt_17949, 0)
                __upd_alt_17949_size_17963 = glam_size(_upd_alt_17949, 1)
                _upd_use_dense_17954 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _upd_to_sparse_17964 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_W_alt_17933, _W_in_dense_17936, _upd_alt_17949, _upd_to_sparse_17964, _upd_use_dense_17954, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_8bf89fa6056e452c8a22f561df5fcda5(__upd_alt_17949_stored_17960, __upd_alt_17949_stored_17961, __upd_alt_17949_size_17962, __upd_alt_17949_size_17963, _W_alt_17933, _W_in_dense_17936, _upd_alt_17949, G, H, W, bc_update, d, nS0, paths, upd, _upd_use_dense_17954, _upd_to_sparse_17964)
                __upd_alt_17949_size_17962 = glam_release!(__upd_alt_17949_size_17962, glam_args)
                __upd_alt_17949_size_17963 = glam_release!(__upd_alt_17949_size_17963, glam_args)
                __upd_alt_17949_stored_17960 = glam_release!(__upd_alt_17949_stored_17960, glam_args)
                __upd_alt_17949_stored_17961 = glam_release!(__upd_alt_17949_stored_17961, glam_args)
                if _upd_to_sparse_17964[]
                    _upd_to_sparse_17964 = glam_release!(_upd_to_sparse_17964, glam_args)
                    upd = glam_release!(upd, glam_args)
                    upd = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_upd_alt_17949, 0), finch_size(_upd_alt_17949, 1), ))
                    (_W_alt_17933, _W_in_dense_17936, _upd_alt_17949, _upd_use_dense_17954, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_9341fe96c2ec4d80bb0fa646b43be694(_upd_alt_17949, _W_alt_17933, _W_in_dense_17936, _upd_use_dense_17954, G, H, W, bc_update, d, nS0, paths, upd, finch_size(_upd_alt_17949, 0), finch_size(_upd_alt_17949, 1))
                else
                    _upd_to_sparse_17964 = glam_release!(_upd_to_sparse_17964, glam_args)
                end
            else
                upd = glam_release!(upd, glam_args)
                upd = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_H_slice_17790, 0), finch_size(_H_slice_17790, 1), ))
                (_W_alt_17933, _W_in_dense_17936, _upd_alt_17949, _upd_use_dense_17954, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_9659ee09a90e483eb212e9f99fac8625(_H_slice_17790, G, _W_alt_17933, _W_in_dense_17936, _upd_alt_17949, _upd_use_dense_17954, H, W, bc_update, d, nS0, paths, upd, finch_size(_H_slice_17790, 0), finch_size(_H_slice_17790, 1), finch_size(G, 1))
                _H_slice_17790 = glam_release!(_H_slice_17790, glam_args)
            end
            _upd_in_dense_17952 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_W_alt_17933, _W_in_dense_17936, _upd_alt_17949, _upd_in_dense_17952, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_093d9495edc243b187b1a58909f35a52(_upd_use_dense_17954, _W_alt_17933, _W_in_dense_17936, _upd_alt_17949, G, H, W, bc_update, d, nS0, paths, upd, _upd_in_dense_17952)
            _upd_use_dense_17954 = glam_release!(_upd_use_dense_17954, glam_args)
        else
            _W_use_dense_17938 = glam_release!(_W_use_dense_17938, glam_args)
            __upd_alt_17949_size_17966 = glam_size(_upd_alt_17949, 0)
            __upd_alt_17949_size_17967 = glam_size(_upd_alt_17949, 1)
            __H_slice_17790_stored_17968 = glam_dimension_size(_H_slice_17790, 0)
            __H_slice_17790_stored_17969 = glam_dimension_size(_H_slice_17790, 1)
            _upd_est_17970 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _upd_use_dense_17965 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_H_slice_17790, _W_alt_17933, _W_in_dense_17936, _upd_alt_17949, _upd_use_dense_17965, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_0df9039b155b4b86b3d0ffe8abb8bb8a(__H_slice_17790_stored_17968, __H_slice_17790_stored_17969, __upd_alt_17949_size_17966, __upd_alt_17949_size_17967, _H_slice_17790, _W_alt_17933, _W_in_dense_17936, _upd_alt_17949, G, H, W, bc_update, d, nS0, paths, upd, _upd_est_17970, _upd_use_dense_17965)
            __H_slice_17790_stored_17968 = glam_release!(__H_slice_17790_stored_17968, glam_args)
            __H_slice_17790_stored_17969 = glam_release!(__H_slice_17790_stored_17969, glam_args)
            __upd_alt_17949_size_17966 = glam_release!(__upd_alt_17949_size_17966, glam_args)
            __upd_alt_17949_size_17967 = glam_release!(__upd_alt_17949_size_17967, glam_args)
            _upd_est_17970 = glam_release!(_upd_est_17970, glam_args)
            if _upd_use_dense_17965[]
                _upd_alt_17949 = glam_release!(_upd_alt_17949, glam_args)
                _upd_alt_17949 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_H_slice_17790, 0), finch_size(_H_slice_17790, 1), ))
                __upd_alt_17949_nnz_count_17953 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___upd_alt_17949_nnz_count_17953_local_24026 = Finch.Scalar{0, Int64}(0)
                (_W_alt_17933, _W_in_dense_17936, _upd_alt_17949, G, H, W, bc_update, d, nS0, paths, upd, __upd_alt_17949_nnz_count_17953, ) = kernel_0e6499dcd7b64d368e02fcf614994067(_H_slice_17790, G, W, _W_alt_17933, _W_in_dense_17936, H, bc_update, d, nS0, paths, upd, _upd_alt_17949, __upd_alt_17949_nnz_count_17953, ___upd_alt_17949_nnz_count_17953_local_24026, finch_size(_H_slice_17790, 0), finch_size(_H_slice_17790, 1), finch_size(G, 1))
                ___upd_alt_17949_nnz_count_17953_local_24026 = glam_release!(___upd_alt_17949_nnz_count_17953_local_24026, glam_args)
                _H_slice_17790 = glam_release!(_H_slice_17790, glam_args)
                _upd_use_dense_17965 = glam_release!(_upd_use_dense_17965, glam_args)
                __upd_alt_17949_stored_17971 = glam_nnz(_upd_alt_17949, __upd_alt_17949_nnz_count_17953, 0)
                __upd_alt_17949_stored_17972 = glam_nnz(_upd_alt_17949, __upd_alt_17949_nnz_count_17953, 1)
                __upd_alt_17949_nnz_count_17953 = glam_release!(__upd_alt_17949_nnz_count_17953, glam_args)
                __upd_alt_17949_size_17973 = glam_size(_upd_alt_17949, 0)
                __upd_alt_17949_size_17974 = glam_size(_upd_alt_17949, 1)
                _upd_use_dense_17965 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _upd_to_sparse_17975 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_W_alt_17933, _W_in_dense_17936, _upd_alt_17949, _upd_to_sparse_17975, _upd_use_dense_17965, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_8bf89fa6056e452c8a22f561df5fcda5(__upd_alt_17949_stored_17971, __upd_alt_17949_stored_17972, __upd_alt_17949_size_17973, __upd_alt_17949_size_17974, _W_alt_17933, _W_in_dense_17936, _upd_alt_17949, G, H, W, bc_update, d, nS0, paths, upd, _upd_use_dense_17965, _upd_to_sparse_17975)
                __upd_alt_17949_size_17973 = glam_release!(__upd_alt_17949_size_17973, glam_args)
                __upd_alt_17949_size_17974 = glam_release!(__upd_alt_17949_size_17974, glam_args)
                __upd_alt_17949_stored_17971 = glam_release!(__upd_alt_17949_stored_17971, glam_args)
                __upd_alt_17949_stored_17972 = glam_release!(__upd_alt_17949_stored_17972, glam_args)
                if _upd_to_sparse_17975[]
                    _upd_to_sparse_17975 = glam_release!(_upd_to_sparse_17975, glam_args)
                    upd = glam_release!(upd, glam_args)
                    upd = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_upd_alt_17949, 0), finch_size(_upd_alt_17949, 1), ))
                    (_W_alt_17933, _W_in_dense_17936, _upd_alt_17949, _upd_use_dense_17965, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_9341fe96c2ec4d80bb0fa646b43be694(_upd_alt_17949, _W_alt_17933, _W_in_dense_17936, _upd_use_dense_17965, G, H, W, bc_update, d, nS0, paths, upd, finch_size(_upd_alt_17949, 0), finch_size(_upd_alt_17949, 1))
                else
                    _upd_to_sparse_17975 = glam_release!(_upd_to_sparse_17975, glam_args)
                end
            else
                upd = glam_release!(upd, glam_args)
                upd = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_H_slice_17790, 0), finch_size(_H_slice_17790, 1), ))
                (_W_alt_17933, _W_in_dense_17936, _upd_alt_17949, _upd_use_dense_17965, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_8c93373c609c48188cbf39b77a01dcd9(_H_slice_17790, G, W, _W_alt_17933, _W_in_dense_17936, _upd_alt_17949, _upd_use_dense_17965, H, bc_update, d, nS0, paths, upd, finch_size(_H_slice_17790, 0), finch_size(_H_slice_17790, 1), finch_size(G, 1))
                _H_slice_17790 = glam_release!(_H_slice_17790, glam_args)
            end
            _upd_in_dense_17952 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_W_alt_17933, _W_in_dense_17936, _upd_alt_17949, _upd_in_dense_17952, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_093d9495edc243b187b1a58909f35a52(_upd_use_dense_17965, _W_alt_17933, _W_in_dense_17936, _upd_alt_17949, G, H, W, bc_update, d, nS0, paths, upd, _upd_in_dense_17952)
            _upd_use_dense_17965 = glam_release!(_upd_use_dense_17965, glam_args)
        end
        if _upd_in_dense_17952[]
            (_W_alt_17933, _W_in_dense_17936, _upd_alt_17949, _upd_in_dense_17952, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_4f9d3b217e5e42c4976535c0b6c98f3b(bc_update, _upd_alt_17949, paths, _W_alt_17933, _W_in_dense_17936, _upd_in_dense_17952, G, H, W, d, nS0, upd, finch_size(bc_update, 0), finch_size(bc_update, 1))
        else
            (_W_alt_17933, _W_in_dense_17936, _upd_alt_17949, _upd_in_dense_17952, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_ad55e06c50554b6a88ede318d126b745(bc_update, upd, paths, _W_alt_17933, _W_in_dense_17936, _upd_alt_17949, _upd_in_dense_17952, G, H, W, d, nS0, finch_size(bc_update, 0), finch_size(bc_update, 1))
        end
        _d_17798 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _condition_17801 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        glam_release!(d, glam_args)
        (_W_alt_17933, _W_in_dense_17936, _condition_17801, _upd_alt_17949, _upd_in_dense_17952, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_68beb682317143d28abd165263817aea(d, _W_alt_17933, _W_in_dense_17936, _upd_alt_17949, _upd_in_dense_17952, G, H, W, bc_update, nS0, paths, upd, _d_17798, _condition_17801)
    end
    _condition_17801 = glam_release!(_condition_17801, glam_args)
    _W_alt_17933 = glam_release!(_W_alt_17933, glam_args)
    _upd_alt_17949 = glam_release!(_upd_alt_17949, glam_args)
    H = glam_release!(H, glam_args)
    W = glam_release!(W, glam_args)
    d = glam_release!(d, glam_args)
    paths = glam_release!(paths, glam_args)
    upd = glam_release!(upd, glam_args)
    if _W_in_dense_17936[]
        _W_in_dense_17936 = glam_release!(_W_in_dense_17936, glam_args)
    else
        _W_in_dense_17936 = glam_release!(_W_in_dense_17936, glam_args)
    end
    if _upd_in_dense_17952[]
        _upd_in_dense_17952 = glam_release!(_upd_in_dense_17952, glam_args)
    else
        _upd_in_dense_17952 = glam_release!(_upd_in_dense_17952, glam_args)
    end
    centrality = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(bc_update, 1), ))
    _centrality_17796 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(bc_update, 1), ))
    _nS0_local_24360 = Finch.Scalar{0, Int64}(0)
    glam_release!(centrality, glam_args)
    (centrality, ) = kernel_308f73adcbce410e9fea9efe57fe4e4f(bc_update, nS0, centrality, _centrality_17796, _nS0_local_24360, finch_size(bc_update, 0), finch_size(bc_update, 1))
    _nS0_local_24360 = glam_release!(_nS0_local_24360, glam_args)
    bc_update = glam_release!(bc_update, glam_args)
    nS0 = glam_release!(nS0, glam_args)
    return (centrality, )
end

function glam_call(sources, perms, targets, args...)
    empty!(GLAM_TRANSPOSES)
    empty!(GLAM_PROVIDED)
    glam_register_transposes!(sources, perms, targets)
    results = betweenness(args...)
    empty!(GLAM_TRANSPOSES)
    empty!(GLAM_PROVIDED)
    return results
end

end
