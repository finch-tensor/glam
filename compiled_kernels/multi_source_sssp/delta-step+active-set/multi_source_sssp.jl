module Glam_multi_source_sssp

using Finch

const GLAM_ARG_NAMES = ("G", "S", )

first_arg(x, y...) = x
# Python modes count from the last Julia axis, starting at 0.
finch_size(t, mode) = size(t)[length(size(t)) - mode]

# The value of the 0-d tensor t, which a kernel takes as a Finch.Scalar.
function glam_scalar_value(t)
    val = t.lvl.val
    return isempty(val) ? Finch.fill_value(t) : val[1]
end

# Store the value of the Finch.Scalar s, which a kernel ran on, in the 0-d
# tensor t it stands for.
function glam_scalar_store!(t, s)
    val = t.lvl.val
    isempty(val) ? push!(val, s.val) : (val[1] = s.val)
    return t
end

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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #ok#19798 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#19799 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#19799, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Scalar{true, Bool}(true)
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = 1
        v7 = 1
        v8 = 1
        v9 = 1
    Finch.@finch_kernel function kernel_cfbc4e09074942599233846666ce252c_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v3 .= Inf
        for v14 = 1:v6
            for v15 = 1:v7
                v3[v15,v14] <<Finch.initwrite(Inf)>>= ifelse(v0[v15,v14],0.0,Inf)
            end
        end
        v4 .= true
        for v16 = 1:v8
            for v17 = 1:v9
                v4[] &= (0 <= v1[v17,v16])
            end
        end
        v5 .= false
        v5[] <<Finch.initwrite(false)>>= v4[]
        return v5,v3,v2,v1
    end
end)

function kernel_cfbc4e09074942599233846666ce252c(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9)
    glam_s_v4 = Finch.Scalar{true, Bool}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_results = kernel_cfbc4e09074942599233846666ce252c_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, v7, v8, v9)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    return map(x -> x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 1
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#19766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19767 :: FiberTensorFType(ElementLevelFType(fv=inf))
# produces: #delta#19766, #start#19767, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{Inf, Float64}(Inf)
        v4 = 1
        v5 = 1
    Finch.@finch_kernel function kernel_87c6618b843b4ce6a680c213d976ca9c_scalars(v0,v1,v2,v3,v4,v5)
        v2[] := 2.0
        v3 .= Inf
        for v8 = 1:v4
            for v9 = 1:v5
                v3[] <<min>>= v0[v9,v8]
            end
        end
        return v2,v3,v0,v1
    end
end)

function kernel_87c6618b843b4ce6a680c213d976ca9c(v0, v1, v2, v3, v4, v5)
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v3))
    glam_results = kernel_87c6618b843b4ce6a680c213d976ca9c_scalars(v0, v1, glam_s_v2, glam_s_v3, v4, v5)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    return map(x -> x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 2
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#19766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#19768 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #init_arg#19769 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#19770 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#19767 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #ok#19777 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#19797 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#19768, #condition#19797, #delta#19766, #init_arg#19769, #init_arg#19770, #start#19767, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Scalar{0, Int64}(0)
        v4 = Finch.Scalar{0, Int64}(0)
        v5 = Finch.Scalar{Inf, Float64}(Inf)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Scalar{true, Bool}(true)
        v8 = Finch.Scalar{false, Bool}(false)
        v9 = 1
        v10 = 1
    Finch.@finch_kernel function kernel_2f6b36fcb9584d64885858ad1f886a10_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v7 .= true
        for v15 = 1:v9
            for v16 = 1:v10
                let v17 = v0[v16,v15]
                    v7[] &= Finch.or(isequal(v17,Inf),!((v1[] <= v17)))
                end
            end
        end
        v8 .= false
        v8[] <<Finch.initwrite(false)>>= v7[]
        return v2,v8,v1,v3,v4,v5,v6,v0
    end
end)

function kernel_2f6b36fcb9584d64885858ad1f886a10(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{true, Bool}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_results = kernel_2f6b36fcb9584d64885858ad1f886a10_scalars(v0, glam_s_v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, v9, v10)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    return map(x -> x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 3
# arguments: #D_bucket#19768 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#19782 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #delta#19766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19767 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#19778 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#19779 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#19785 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#19768, #D_reached#19782, #bucket#19778, #condition#19785, #delta#19766, #start#19767, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{Inf, Float64}(Inf)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Scalar{0, Int64}(0)
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_4605eed8d5174698b67b0ac74a5d621b_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v6[] := 0
        v7[] := 1
        v8 .= false
        v8[] <<Finch.initwrite(false)>>= (v7[] > 0)
        return v0,v1,v6,v8,v2,v3,v4,v5
    end
end)

function kernel_4605eed8d5174698b67b0ac74a5d621b(v0, v1, v2, v3, v4, v5, v6, v7, v8)
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{0, Int64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_results = kernel_4605eed8d5174698b67b0ac74a5d621b_scalars(v0, v1, glam_s_v2, glam_s_v3, v4, v5, glam_s_v6, glam_s_v7, glam_s_v8)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    return map(x -> x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 4
# arguments: #start#19767 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#19778 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19782_new#19808_alt#19849 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19782_new#19808 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19801_alt#19832 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19860 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19873 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#19780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19781 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19801 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#19768_prev#19800 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #changed#19809 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19801_in_dense#19835 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#19782_new#19808_in_dense#19852 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19801_nnz_count#19836 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#19782_new#19808_alt#19849, ###D_reached#19782_new#19808_in_dense#19852, ##D_bucket#19768_prev#19800, ##D_reached#19782_new#19808, ##active#19801_alt#19832, ##active#19801_in_dense#19835, #G_stored#19860, #G_stored#19873, #active#19801, #bucket#19778, #changed#19809, #delta#19766, #hi#19781, #lo#19780, #start#19767, D, G, ##active#19801_nnz_count#19836
eval(let
        v0 = Finch.Scalar{Inf, Float64}(Inf)
        v1 = Finch.Scalar{0, Int64}(0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Scalar{false, Bool}(false)
        v15 = Finch.Scalar{false, Bool}(false)
        v16 = Finch.Scalar{false, Bool}(false)
        v17 = Finch.Scalar{0, Int64}(0)
        v18 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_d9aae1292c40467496a336089decc403_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v10[] := (v0[] + (v1[] * v2[]))
        v11[] := (v0[] + ((v1[] + 1) * v2[]))
        v12 .= Inf
        v17 .= 0
        v13 .= Inf
        for v32 = 1:v18
            for v33 = 1:v19
                let v34 = v3[v33,v32]
                    v12[v33,v32] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v34 >= v10[]),(v34 < v11[])),v34,Inf)
                    v17[] += !isequal(ifelse(Finch.and((v34 >= v10[]),(v34 < v11[])),v34,Inf),Inf)
                    v13[v33,v32] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v34 >= v10[]),(v34 < v11[])),v34,Inf)
                end
            end
        end
        v14[] := true
        v15[] := true
        v16[] := true
        return v4,v16,v13,v5,v6,v15,v7,v8,v12,v1,v14,v2,v11,v10,v0,v3,v9,v17
    end
end)

function kernel_d9aae1292c40467496a336089decc403(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19)
    glam_s_v0 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v14 = Finch.Scalar{false, Bool}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_s_v17 = Finch.Scalar{0, Int64}(glam_scalar_value(v17))
    glam_results = kernel_d9aae1292c40467496a336089decc403_scalars(glam_s_v0, glam_s_v1, glam_s_v2, v3, v4, v5, v6, glam_s_v7, glam_s_v8, v9, glam_s_v10, glam_s_v11, v12, v13, glam_s_v14, glam_s_v15, glam_s_v16, glam_s_v17, v18, v19)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v17, glam_s_v17)
    return map(x -> x === glam_s_v17 ? v17 : x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 5
# arguments: ##active#19801_stored#19857 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19801_stored#19858 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#19859 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#19860 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#19782_new#19808_size#19855 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#19782_new#19808_size#19856 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#19782_new#19808_alt#19849 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#19768_prev#19800 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19782_new#19808 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19801_alt#19832 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19873 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19801 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19778 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19781 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19767 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19782_new#19808_est#19861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#19782_new#19808_use_dense#19854 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19782_new#19808_alt#19849, ###D_reached#19782_new#19808_use_dense#19854, ##D_bucket#19768_prev#19800, ##D_reached#19782_new#19808, ##active#19801_alt#19832, #G_stored#19860, #G_stored#19873, #active#19801, #bucket#19778, #delta#19766, #hi#19781, #lo#19780, #start#19767, D, G
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0, Int64}(0)
        v5 = Finch.Scalar{0, Int64}(0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Scalar{Inf, Float64}(Inf)
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Scalar{0.0, Float64}(0.0)
        v20 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_5dd15620d0cd4a83ab2bed283d689bf4_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v19[] := min(((max(v0[],1) * max(min(v1[],v2[]),1)) * max(v3[],1)),(v4[] * v5[]))
        v20[] := (v19[] > (0.04 * (v4[] * v5[])))
        return v6,v20,v7,v8,v9,v3,v10,v11,v12,v13,v14,v15,v16,v17,v18
    end
end)

function kernel_5dd15620d0cd4a83ab2bed283d689bf4(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0, Int64}(glam_scalar_value(v5))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v16))
    glam_s_v19 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v19))
    glam_s_v20 = Finch.Scalar{false, Bool}(glam_scalar_value(v20))
    glam_results = kernel_5dd15620d0cd4a83ab2bed283d689bf4_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, v8, v9, glam_s_v10, v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, glam_s_v16, v17, v18, glam_s_v19, glam_s_v20)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v19, glam_s_v19)
    glam_scalar_store!(v20, glam_s_v20)
    return map(x -> x === glam_s_v20 ? v20 : x === glam_s_v19 ? v19 : x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v10 ? v10 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 6
# arguments: #active#19801 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19782_new#19808_alt#19849 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#19768_prev#19800 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19801_alt#19832 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19860 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19873 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#19778 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19781 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19767 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19782_new#19808 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19782_new#19808_nnz_count#19853 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#19782_new#19808_alt#19849, ##D_bucket#19768_prev#19800, ##D_reached#19782_new#19808, ##active#19801_alt#19832, #G_stored#19860, #G_stored#19873, #active#19801, #bucket#19778, #delta#19766, #hi#19781, #lo#19780, #start#19767, D, G, ###D_reached#19782_new#19808_nnz_count#19853
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{Inf, Float64}(Inf)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = 1
        v16 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_e2b9ae96e7eb4366b47362809a3836f6_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18)
        v13 .= Inf
        for v29 = 1:v15
            for v30 = 1:v16
                let v31 = v0[v30,v29]
                    if !isequal(v31,Inf)
                        for v32 = 1:v18
                            v13[v32,v29] <<min>>= (v31 + v1[v32,v30])
                        end
                    end
                end
            end
        end
        v14 .= 0
        for v33 = 1:v15
            for v34 = 1:v18
                v14[] += !isequal(v13[v34,v33],Inf)
            end
        end
        return v2,v3,v13,v4,v5,v6,v0,v7,v8,v9,v10,v11,v12,v1,v14
    end
end)

function kernel_e2b9ae96e7eb4366b47362809a3836f6(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v18)
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v11))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_results = kernel_e2b9ae96e7eb4366b47362809a3836f6_scalars(v0, v1, v2, v3, v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, v12, v13, glam_s_v14, v15, v16, v18)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v14, glam_s_v14)
    return map(x -> x === glam_s_v14 ? v14 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x, glam_results)
end

# block kernel 7
# arguments: ###D_reached#19782_new#19808_stored#19862 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#19782_new#19808_stored#19863 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#19782_new#19808_size#19864 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#19782_new#19808_size#19865 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#19782_new#19808_alt#19849 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#19768_prev#19800 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19782_new#19808 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19801_alt#19832 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19860 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19873 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19801 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19778 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19781 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19767 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19782_new#19808_use_dense#19854 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#19782_new#19808_to_sparse#19866 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19782_new#19808_alt#19849, ###D_reached#19782_new#19808_to_sparse#19866, ###D_reached#19782_new#19808_use_dense#19854, ##D_bucket#19768_prev#19800, ##D_reached#19782_new#19808, ##active#19801_alt#19832, #G_stored#19860, #G_stored#19873, #active#19801, #bucket#19778, #delta#19766, #hi#19781, #lo#19780, #start#19767, D, G
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Scalar{0, Int64}(0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{Inf, Float64}(Inf)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Scalar{false, Bool}(false)
        v19 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_5b8581e894ea4f0d9604e3c59ffdc637_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v18[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v19 .= false
        v19[] <<Finch.initwrite(false)>>= !(v18[])
        return v4,v19,v18,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17
    end
end)

function kernel_5b8581e894ea4f0d9604e3c59ffdc637(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v15))
    glam_s_v18 = Finch.Scalar{false, Bool}(glam_scalar_value(v18))
    glam_s_v19 = Finch.Scalar{false, Bool}(glam_scalar_value(v19))
    glam_results = kernel_5b8581e894ea4f0d9604e3c59ffdc637_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, v5, v6, v7, glam_s_v8, glam_s_v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17, glam_s_v18, glam_s_v19)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v18, glam_s_v18)
    glam_scalar_store!(v19, glam_s_v19)
    return map(x -> x === glam_s_v19 ? v19 : x === glam_s_v18 ? v18 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 8
# arguments: ##D_reached#19782_new#19808 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19782_new#19808_use_dense#19854 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#19768_prev#19800 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19801_alt#19832 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19860 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19873 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19801 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19778 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19781 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19767 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19782_new#19808_alt#19849 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#19782_new#19808_alt#19849, ###D_reached#19782_new#19808_use_dense#19854, ##D_bucket#19768_prev#19800, ##D_reached#19782_new#19808, ##active#19801_alt#19832, #G_stored#19860, #G_stored#19873, #active#19801, #bucket#19778, #delta#19766, #hi#19781, #lo#19780, #start#19767, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Scalar{false, Bool}(false)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{Inf, Float64}(Inf)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_7fc7024ed2f644e1bab1af96190ec900_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v14 .= Inf
        for v29 = 1:v15
            for v30 = 1:v16
                let v31 = v0[v30,v29]
                    if !isequal(v31,Inf)
                        v14[v30,v29] <<Finch.initwrite(Inf)>>= v31
                    end
                end
            end
        end
        return v14,v1,v2,v0,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13
    end
end)

function kernel_7fc7024ed2f644e1bab1af96190ec900(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v11))
    glam_results = kernel_7fc7024ed2f644e1bab1af96190ec900_scalars(v0, glam_s_v1, v2, v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, v12, v13, v14, v15, v16)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 9
# arguments: #active#19801 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19782_new#19808_use_dense#19854 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#19768_prev#19800 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19782_new#19808 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19801_alt#19832 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19860 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19873 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#19778 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19781 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19767 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19782_new#19808_alt#19849 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#19782_new#19808_alt#19849, ###D_reached#19782_new#19808_use_dense#19854, ##D_bucket#19768_prev#19800, ##D_reached#19782_new#19808, ##active#19801_alt#19832, #G_stored#19860, #G_stored#19873, #active#19801, #bucket#19778, #delta#19766, #hi#19781, #lo#19780, #start#19767, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{Inf, Float64}(Inf)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = 1
        v16 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_6cfa7c7a55564d8396fe2db740c015f6_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18)
        v14 .= Inf
        for v29 = 1:v15
            for v30 = 1:v16
                let v31 = v0[v30,v29]
                    if !isequal(v31,Inf)
                        for v32 = 1:v18
                            let v33 = v1[v32,v30]
                                if !isequal((v31 + v33),Inf)
                                    v14[v32,v29] <<min>>= (v31 + v33)
                                end
                            end
                        end
                    end
                end
            end
        end
        return v14,v2,v3,v4,v5,v6,v7,v0,v8,v9,v10,v11,v12,v13,v1
    end
end)

function kernel_6cfa7c7a55564d8396fe2db740c015f6(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v18)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v12))
    glam_results = kernel_6cfa7c7a55564d8396fe2db740c015f6_scalars(v0, v1, glam_s_v2, v3, v4, v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, v15, v16, v18)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 10
# arguments: ###D_reached#19782_new#19808_use_dense#19854 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#19782_new#19808_alt#19849 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#19768_prev#19800 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19782_new#19808 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19801_alt#19832 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19860 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19873 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19801 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19778 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19781 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19767 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19782_new#19808_in_dense#19852 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19782_new#19808_alt#19849, ###D_reached#19782_new#19808_in_dense#19852, ##D_bucket#19768_prev#19800, ##D_reached#19782_new#19808, ##active#19801_alt#19832, #G_stored#19860, #G_stored#19873, #active#19801, #bucket#19778, #delta#19766, #hi#19781, #lo#19780, #start#19767, D, G
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{Inf, Float64}(Inf)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_071eb24bf66845ecbb0ee37c68bbcf40_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= v0[]
        return v1,v15,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

function kernel_071eb24bf66845ecbb0ee37c68bbcf40(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v12))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_results = kernel_071eb24bf66845ecbb0ee37c68bbcf40_scalars(glam_s_v0, v1, v2, v3, v4, glam_s_v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v15, glam_s_v15)
    return map(x -> x === glam_s_v15 ? v15 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 11
# arguments: ###active#19801_alt#19832_size#19870 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#19801_alt#19832_stored#19871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#19872 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#19873 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#19782_new#19808_size#19868 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#19782_new#19808_size#19869 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#19782_new#19808_alt#19849 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#19768_prev#19800 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19782_new#19808 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19801_alt#19832 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19860 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19801 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19778 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19781 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19767 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19782_new#19808_est#19874 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#19782_new#19808_use_dense#19867 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19782_new#19808_alt#19849, ###D_reached#19782_new#19808_use_dense#19867, ##D_bucket#19768_prev#19800, ##D_reached#19782_new#19808, ##active#19801_alt#19832, #G_stored#19860, #G_stored#19873, #active#19801, #bucket#19778, #delta#19766, #hi#19781, #lo#19780, #start#19767, D, G
eval(let
        v0 = Finch.Scalar{0, Int64}(0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0, Int64}(0)
        v5 = Finch.Scalar{0, Int64}(0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Scalar{Inf, Float64}(Inf)
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Scalar{0.0, Float64}(0.0)
        v20 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_c60d8c90d652417d987b3f3202bab713_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v19[] := min(((max(v0[],1) * max(min(v1[],v2[]),1)) * max(v3[],1)),(v4[] * v5[]))
        v20[] := (v19[] > (0.04 * (v4[] * v5[])))
        return v6,v20,v7,v8,v9,v10,v3,v11,v12,v13,v14,v15,v16,v17,v18
    end
end)

function kernel_c60d8c90d652417d987b3f3202bab713(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20)
    glam_s_v0 = Finch.Scalar{0, Int64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0, Int64}(glam_scalar_value(v5))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v16))
    glam_s_v19 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v19))
    glam_s_v20 = Finch.Scalar{false, Bool}(glam_scalar_value(v20))
    glam_results = kernel_c60d8c90d652417d987b3f3202bab713_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, v8, v9, glam_s_v10, v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, glam_s_v16, v17, v18, glam_s_v19, glam_s_v20)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v19, glam_s_v19)
    glam_scalar_store!(v20, glam_s_v20)
    return map(x -> x === glam_s_v20 ? v20 : x === glam_s_v19 ? v19 : x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v10 ? v10 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 12
# arguments: ##active#19801_alt#19832 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19782_new#19808_alt#19849 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#19768_prev#19800 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19860 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19873 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19801 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19778 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19781 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19767 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19782_new#19808 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19782_new#19808_nnz_count#19853 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#19782_new#19808_alt#19849, ##D_bucket#19768_prev#19800, ##D_reached#19782_new#19808, ##active#19801_alt#19832, #G_stored#19860, #G_stored#19873, #active#19801, #bucket#19778, #delta#19766, #hi#19781, #lo#19780, #start#19767, D, G, ###D_reached#19782_new#19808_nnz_count#19853
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{Inf, Float64}(Inf)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = 1
        v16 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_66377094f85e4d7b8236ba0ab39b8f23_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18)
        v13 .= Inf
        for v29 = 1:v15
            for v30 = 1:v16
                let v31 = v0[v30,v29]
                    if !isequal(v31,Inf)
                        for v32 = 1:v18
                            v13[v32,v29] <<min>>= (v31 + v1[v32,v30])
                        end
                    end
                end
            end
        end
        v14 .= 0
        for v33 = 1:v15
            for v34 = 1:v18
                v14[] += !isequal(v13[v34,v33],Inf)
            end
        end
        return v2,v3,v13,v0,v4,v5,v6,v7,v8,v9,v10,v11,v12,v1,v14
    end
end)

function kernel_66377094f85e4d7b8236ba0ab39b8f23(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v18)
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v11))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_results = kernel_66377094f85e4d7b8236ba0ab39b8f23_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, v12, v13, glam_s_v14, v15, v16, v18)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v14, glam_s_v14)
    return map(x -> x === glam_s_v14 ? v14 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 13
# arguments: ###D_reached#19782_new#19808_stored#19875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#19782_new#19808_stored#19876 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#19782_new#19808_size#19877 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#19782_new#19808_size#19878 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#19782_new#19808_alt#19849 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#19768_prev#19800 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19782_new#19808 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19801_alt#19832 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19860 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19873 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19801 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19778 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19781 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19767 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19782_new#19808_use_dense#19867 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#19782_new#19808_to_sparse#19879 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19782_new#19808_alt#19849, ###D_reached#19782_new#19808_to_sparse#19879, ###D_reached#19782_new#19808_use_dense#19867, ##D_bucket#19768_prev#19800, ##D_reached#19782_new#19808, ##active#19801_alt#19832, #G_stored#19860, #G_stored#19873, #active#19801, #bucket#19778, #delta#19766, #hi#19781, #lo#19780, #start#19767, D, G
# reuses kernel_5b8581e894ea4f0d9604e3c59ffdc637

# block kernel 14
# arguments: ##D_reached#19782_new#19808 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19782_new#19808_use_dense#19867 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#19768_prev#19800 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19801_alt#19832 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19860 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19873 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19801 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19778 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19781 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19767 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19782_new#19808_alt#19849 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#19782_new#19808_alt#19849, ###D_reached#19782_new#19808_use_dense#19867, ##D_bucket#19768_prev#19800, ##D_reached#19782_new#19808, ##active#19801_alt#19832, #G_stored#19860, #G_stored#19873, #active#19801, #bucket#19778, #delta#19766, #hi#19781, #lo#19780, #start#19767, D, G
# reuses kernel_7fc7024ed2f644e1bab1af96190ec900

# block kernel 15
# arguments: ##active#19801_alt#19832 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19782_new#19808_use_dense#19867 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#19768_prev#19800 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19782_new#19808 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19860 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19873 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19801 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19778 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19781 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19767 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19782_new#19808_alt#19849 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#19782_new#19808_alt#19849, ###D_reached#19782_new#19808_use_dense#19867, ##D_bucket#19768_prev#19800, ##D_reached#19782_new#19808, ##active#19801_alt#19832, #G_stored#19860, #G_stored#19873, #active#19801, #bucket#19778, #delta#19766, #hi#19781, #lo#19780, #start#19767, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{Inf, Float64}(Inf)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = 1
        v16 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_804034800a0a4b528ff5c17ece5fff7c_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18)
        v14 .= Inf
        for v29 = 1:v15
            for v30 = 1:v16
                let v31 = v0[v30,v29]
                    if !isequal(v31,Inf)
                        for v32 = 1:v18
                            let v33 = v1[v32,v30]
                                if !isequal((v31 + v33),Inf)
                                    v14[v32,v29] <<min>>= (v31 + v33)
                                end
                            end
                        end
                    end
                end
            end
        end
        return v14,v2,v3,v4,v0,v5,v6,v7,v8,v9,v10,v11,v12,v13,v1
    end
end)

function kernel_804034800a0a4b528ff5c17ece5fff7c(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v18)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v12))
    glam_results = kernel_804034800a0a4b528ff5c17ece5fff7c_scalars(v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, v15, v16, v18)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 16
# arguments: ###D_reached#19782_new#19808_use_dense#19867 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#19782_new#19808_alt#19849 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#19768_prev#19800 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19782_new#19808 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19801_alt#19832 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19860 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19873 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19801 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19778 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19781 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19767 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19782_new#19808_in_dense#19852 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19782_new#19808_alt#19849, ###D_reached#19782_new#19808_in_dense#19852, ##D_bucket#19768_prev#19800, ##D_reached#19782_new#19808, ##active#19801_alt#19832, #G_stored#19860, #G_stored#19873, #active#19801, #bucket#19778, #delta#19766, #hi#19781, #lo#19780, #start#19767, D, G
# reuses kernel_071eb24bf66845ecbb0ee37c68bbcf40

# block kernel 17
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19782_new#19808 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19782_new#19808_alt#19849 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19782_new#19808_in_dense#19852 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#19768_prev#19800 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19801_alt#19832 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19860 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19873 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19801 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19778 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19781 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19767 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#19782_new#19808_alt#19849, ###D_reached#19782_new#19808_in_dense#19852, ##D_bucket#19768_prev#19800, ##D_reached#19782_new#19808, ##active#19801_alt#19832, #G_stored#19860, #G_stored#19873, #active#19801, #bucket#19778, #delta#19766, #hi#19781, #lo#19780, #start#19767, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{Inf, Float64}(Inf)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_e1e7d5a5d161459291512252bdb1eea3_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        for v29 = 1:v15
            for v30 = 1:v16
                v0[v30,v29] <<min>>= v1[v30,v29]
            end
        end
        return v2,v3,v4,v1,v5,v6,v7,v8,v9,v10,v11,v12,v13,v0,v14
    end
end)

function kernel_e1e7d5a5d161459291512252bdb1eea3(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v13))
    glam_results = kernel_e1e7d5a5d161459291512252bdb1eea3_scalars(v0, v1, v2, glam_s_v3, v4, v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, v16)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 18
# arguments: ###D_reached#19782_new#19808_stored#19840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#19782_new#19808_stored#19841 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19801_size#19838 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#19801_size#19839 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#19782_new#19808_alt#19849 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19782_new#19808_in_dense#19852 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#19768_prev#19800 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19782_new#19808 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19801_alt#19832 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19860 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19873 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19801 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19778 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19781 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19767 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#19801_est#19842 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19801_use_dense#19837 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19782_new#19808_alt#19849, ###D_reached#19782_new#19808_in_dense#19852, ##D_bucket#19768_prev#19800, ##D_reached#19782_new#19808, ##active#19801_alt#19832, ##active#19801_use_dense#19837, #G_stored#19860, #G_stored#19873, #active#19801, #bucket#19778, #delta#19766, #hi#19781, #lo#19780, #start#19767, D, G
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Scalar{0, Int64}(0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Scalar{Inf, Float64}(Inf)
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Scalar{0.0, Float64}(0.0)
        v20 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_f326ccbf0758431298988eedf9052c05_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v19[] := min((v0[] * v1[]),(v2[] * v3[]))
        v20[] := (v19[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v6,v7,v8,v20,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18
    end
end)

function kernel_f326ccbf0758431298988eedf9052c05(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v16))
    glam_s_v19 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v19))
    glam_s_v20 = Finch.Scalar{false, Bool}(glam_scalar_value(v20))
    glam_results = kernel_f326ccbf0758431298988eedf9052c05_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, glam_s_v5, v6, v7, v8, glam_s_v9, glam_s_v10, v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, glam_s_v16, v17, v18, glam_s_v19, glam_s_v20)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v19, glam_s_v19)
    glam_scalar_store!(v20, glam_s_v20)
    return map(x -> x === glam_s_v20 ? v20 : x === glam_s_v19 ? v19 : x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 19
# arguments: ##D_reached#19782_new#19808 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#19768_prev#19800 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#19780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19781 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#19782_new#19808_alt#19849 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19782_new#19808_in_dense#19852 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19801_alt#19832 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19860 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19873 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#19778 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19767 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#19801 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19801_nnz_count#19836 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#19782_new#19808_alt#19849, ###D_reached#19782_new#19808_in_dense#19852, ##D_bucket#19768_prev#19800, ##D_reached#19782_new#19808, ##active#19801_alt#19832, #G_stored#19860, #G_stored#19873, #active#19801, #bucket#19778, #delta#19766, #hi#19781, #lo#19780, #start#19767, D, G, ##active#19801_nnz_count#19836
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{Inf, Float64}(Inf)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_c6f98dbfb5804a86ab75cf7f7a781314_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v14 .= Inf
        v15 .= 0
        for v30 = 1:v16
            for v31 = 1:v17
                let v32 = v2[v31,v30]
                    let v33 = v1[v31,v30]
                        let v34 = v0[v31,v30]
                            v14[v31,v30] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v34,Inf),!isequal(v33,ifelse(Finch.and((v32 >= v3[]),(v32 < v4[])),v32,Inf))),ifelse(Finch.and((v32 >= v3[]),(v32 < v4[])),v32,Inf),Inf)
                            v15[] += !isequal(ifelse(Finch.and(!isequal(v34,Inf),!isequal(v33,ifelse(Finch.and((v32 >= v3[]),(v32 < v4[])),v32,Inf))),ifelse(Finch.and((v32 >= v3[]),(v32 < v4[])),v32,Inf),Inf),Inf)
                        end
                    end
                end
            end
        end
        return v5,v6,v1,v0,v7,v8,v9,v14,v10,v11,v4,v3,v12,v2,v13,v15
    end
end)

function kernel_c6f98dbfb5804a86ab75cf7f7a781314(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v12))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_results = kernel_c6f98dbfb5804a86ab75cf7f7a781314_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, v16, v17)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v15, glam_s_v15)
    return map(x -> x === glam_s_v15 ? v15 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 20
# arguments: ##active#19801_stored#19843 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19801_stored#19844 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19801_size#19845 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#19801_size#19846 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#19782_new#19808_alt#19849 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19782_new#19808_in_dense#19852 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#19768_prev#19800 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19782_new#19808 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19801_alt#19832 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19860 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19873 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19801 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19778 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19781 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19767 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#19801_use_dense#19837 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19801_to_sparse#19847 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19782_new#19808_alt#19849, ###D_reached#19782_new#19808_in_dense#19852, ##D_bucket#19768_prev#19800, ##D_reached#19782_new#19808, ##active#19801_alt#19832, ##active#19801_to_sparse#19847, ##active#19801_use_dense#19837, #G_stored#19860, #G_stored#19873, #active#19801, #bucket#19778, #delta#19766, #hi#19781, #lo#19780, #start#19767, D, G
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Scalar{0, Int64}(0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Scalar{Inf, Float64}(Inf)
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Scalar{false, Bool}(false)
        v20 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_69ed58accb144bc1b7d155538cc1cf58_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v19[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v20 .= false
        v20[] <<Finch.initwrite(false)>>= !(v19[])
        return v4,v5,v6,v7,v8,v20,v19,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18
    end
end)

function kernel_69ed58accb144bc1b7d155538cc1cf58(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v16))
    glam_s_v19 = Finch.Scalar{false, Bool}(glam_scalar_value(v19))
    glam_s_v20 = Finch.Scalar{false, Bool}(glam_scalar_value(v20))
    glam_results = kernel_69ed58accb144bc1b7d155538cc1cf58_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, glam_s_v5, v6, v7, v8, glam_s_v9, glam_s_v10, v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, glam_s_v16, v17, v18, glam_s_v19, glam_s_v20)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v19, glam_s_v19)
    glam_scalar_store!(v20, glam_s_v20)
    return map(x -> x === glam_s_v20 ? v20 : x === glam_s_v19 ? v19 : x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 21
# arguments: #active#19801 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19782_new#19808_alt#19849 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19782_new#19808_in_dense#19852 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#19768_prev#19800 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19782_new#19808 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19801_use_dense#19837 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#19860 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19873 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#19778 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19781 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19767 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#19801_alt#19832 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#19782_new#19808_alt#19849, ###D_reached#19782_new#19808_in_dense#19852, ##D_bucket#19768_prev#19800, ##D_reached#19782_new#19808, ##active#19801_alt#19832, ##active#19801_use_dense#19837, #G_stored#19860, #G_stored#19873, #active#19801, #bucket#19778, #delta#19766, #hi#19781, #lo#19780, #start#19767, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{Inf, Float64}(Inf)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_21a3f89994d94466a5aa66f4556981bd_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v15 .= Inf
        for v30 = 1:v16
            for v31 = 1:v17
                let v32 = v0[v31,v30]
                    if !isequal(v32,Inf)
                        v15[v31,v30] <<Finch.initwrite(Inf)>>= v32
                    end
                end
            end
        end
        return v1,v2,v3,v4,v15,v5,v6,v7,v0,v8,v9,v10,v11,v12,v13,v14
    end
end)

function kernel_21a3f89994d94466a5aa66f4556981bd(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v12))
    glam_results = kernel_21a3f89994d94466a5aa66f4556981bd_scalars(v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, v15, v16, v17)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 22
# arguments: ##D_reached#19782_new#19808 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#19768_prev#19800 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#19780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19781 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#19782_new#19808_alt#19849 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19782_new#19808_in_dense#19852 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19801_use_dense#19837 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#19860 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19873 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19801 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19778 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19767 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#19801_alt#19832 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#19782_new#19808_alt#19849, ###D_reached#19782_new#19808_in_dense#19852, ##D_bucket#19768_prev#19800, ##D_reached#19782_new#19808, ##active#19801_alt#19832, ##active#19801_use_dense#19837, #G_stored#19860, #G_stored#19873, #active#19801, #bucket#19778, #delta#19766, #hi#19781, #lo#19780, #start#19767, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Scalar{false, Bool}(false)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{Inf, Float64}(Inf)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_3ea94010cd9a481cad6570929d68329c_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v15 .= Inf
        for v30 = 1:v16
            for v31 = 1:v17
                let v32 = v2[v31,v30]
                    let v33 = v1[v31,v30]
                        let v34 = v0[v31,v30]
                            if !isequal(ifelse(Finch.and(!isequal(v34,Inf),!isequal(v33,ifelse(Finch.and((v32 >= v3[]),(v32 < v4[])),v32,Inf))),ifelse(Finch.and((v32 >= v3[]),(v32 < v4[])),v32,Inf),Inf),Inf)
                                v15[v31,v30] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v34,Inf),!isequal(v33,ifelse(Finch.and((v32 >= v3[]),(v32 < v4[])),v32,Inf))),ifelse(Finch.and((v32 >= v3[]),(v32 < v4[])),v32,Inf),Inf)
                            end
                        end
                    end
                end
            end
        end
        return v5,v6,v1,v0,v15,v7,v8,v9,v10,v11,v12,v4,v3,v13,v2,v14
    end
end)

function kernel_3ea94010cd9a481cad6570929d68329c(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v13))
    glam_results = kernel_3ea94010cd9a481cad6570929d68329c_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, v16, v17)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 23
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19782_new#19808_alt#19849 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19782_new#19808_in_dense#19852 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#19768_prev#19800 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19782_new#19808 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19801_alt#19832 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19860 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19873 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19801 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19778 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19781 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19767 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#19782_new#19808_alt#19849, ###D_reached#19782_new#19808_in_dense#19852, ##D_bucket#19768_prev#19800, ##D_reached#19782_new#19808, ##active#19801_alt#19832, #G_stored#19860, #G_stored#19873, #active#19801, #bucket#19778, #delta#19766, #hi#19781, #lo#19780, #start#19767, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{Inf, Float64}(Inf)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_d4edcd556ef74a618316681da34689ed_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        for v29 = 1:v15
            for v30 = 1:v16
                v0[v30,v29] <<min>>= v1[v30,v29]
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v0,v14
    end
end)

function kernel_d4edcd556ef74a618316681da34689ed(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v13))
    glam_results = kernel_d4edcd556ef74a618316681da34689ed_scalars(v0, v1, glam_s_v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, v16)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 24
# arguments: ###D_reached#19782_new#19808_stored#19840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#19782_new#19808_stored#19841 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19801_size#19838 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#19801_size#19839 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#19782_new#19808_alt#19849 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19782_new#19808_in_dense#19852 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#19768_prev#19800 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19782_new#19808 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19801_alt#19832 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19860 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19873 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19801 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19778 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19781 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19767 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#19801_est#19842 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19801_use_dense#19837 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19782_new#19808_alt#19849, ###D_reached#19782_new#19808_in_dense#19852, ##D_bucket#19768_prev#19800, ##D_reached#19782_new#19808, ##active#19801_alt#19832, ##active#19801_use_dense#19837, #G_stored#19860, #G_stored#19873, #active#19801, #bucket#19778, #delta#19766, #hi#19781, #lo#19780, #start#19767, D, G
# reuses kernel_f326ccbf0758431298988eedf9052c05

# block kernel 25
# arguments: ###D_reached#19782_new#19808_alt#19849 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#19768_prev#19800 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#19780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19781 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#19782_new#19808_in_dense#19852 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#19782_new#19808 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19801_alt#19832 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19860 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19873 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#19778 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19767 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#19801 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19801_nnz_count#19836 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#19782_new#19808_alt#19849, ###D_reached#19782_new#19808_in_dense#19852, ##D_bucket#19768_prev#19800, ##D_reached#19782_new#19808, ##active#19801_alt#19832, #G_stored#19860, #G_stored#19873, #active#19801, #bucket#19778, #delta#19766, #hi#19781, #lo#19780, #start#19767, D, G, ##active#19801_nnz_count#19836
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{Inf, Float64}(Inf)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_25f5f3eba1d24fc3bb0df27217f7e22c_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v14 .= Inf
        v15 .= 0
        for v30 = 1:v16
            for v31 = 1:v17
                let v32 = v2[v31,v30]
                    let v33 = v1[v31,v30]
                        let v34 = v0[v31,v30]
                            v14[v31,v30] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v34,Inf),!isequal(v33,ifelse(Finch.and((v32 >= v3[]),(v32 < v4[])),v32,Inf))),ifelse(Finch.and((v32 >= v3[]),(v32 < v4[])),v32,Inf),Inf)
                            v15[] += !isequal(ifelse(Finch.and(!isequal(v34,Inf),!isequal(v33,ifelse(Finch.and((v32 >= v3[]),(v32 < v4[])),v32,Inf))),ifelse(Finch.and((v32 >= v3[]),(v32 < v4[])),v32,Inf),Inf),Inf)
                        end
                    end
                end
            end
        end
        return v0,v5,v1,v6,v7,v8,v9,v14,v10,v11,v4,v3,v12,v2,v13,v15
    end
end)

function kernel_25f5f3eba1d24fc3bb0df27217f7e22c(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v12))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_results = kernel_25f5f3eba1d24fc3bb0df27217f7e22c_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, v16, v17)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v15, glam_s_v15)
    return map(x -> x === glam_s_v15 ? v15 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 26
# arguments: ##active#19801_stored#19843 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19801_stored#19844 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19801_size#19845 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#19801_size#19846 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#19782_new#19808_alt#19849 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19782_new#19808_in_dense#19852 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#19768_prev#19800 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19782_new#19808 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19801_alt#19832 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19860 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19873 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19801 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19778 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19781 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19767 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#19801_use_dense#19837 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19801_to_sparse#19847 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19782_new#19808_alt#19849, ###D_reached#19782_new#19808_in_dense#19852, ##D_bucket#19768_prev#19800, ##D_reached#19782_new#19808, ##active#19801_alt#19832, ##active#19801_to_sparse#19847, ##active#19801_use_dense#19837, #G_stored#19860, #G_stored#19873, #active#19801, #bucket#19778, #delta#19766, #hi#19781, #lo#19780, #start#19767, D, G
# reuses kernel_69ed58accb144bc1b7d155538cc1cf58

# block kernel 27
# arguments: #active#19801 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19782_new#19808_alt#19849 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19782_new#19808_in_dense#19852 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#19768_prev#19800 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19782_new#19808 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19801_use_dense#19837 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#19860 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19873 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#19778 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19781 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19767 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#19801_alt#19832 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#19782_new#19808_alt#19849, ###D_reached#19782_new#19808_in_dense#19852, ##D_bucket#19768_prev#19800, ##D_reached#19782_new#19808, ##active#19801_alt#19832, ##active#19801_use_dense#19837, #G_stored#19860, #G_stored#19873, #active#19801, #bucket#19778, #delta#19766, #hi#19781, #lo#19780, #start#19767, D, G
# reuses kernel_21a3f89994d94466a5aa66f4556981bd

# block kernel 28
# arguments: ###D_reached#19782_new#19808_alt#19849 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#19768_prev#19800 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#19780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19781 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#19782_new#19808_in_dense#19852 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#19782_new#19808 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19801_use_dense#19837 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#19860 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19873 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19801 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19778 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19767 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#19801_alt#19832 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#19782_new#19808_alt#19849, ###D_reached#19782_new#19808_in_dense#19852, ##D_bucket#19768_prev#19800, ##D_reached#19782_new#19808, ##active#19801_alt#19832, ##active#19801_use_dense#19837, #G_stored#19860, #G_stored#19873, #active#19801, #bucket#19778, #delta#19766, #hi#19781, #lo#19780, #start#19767, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Scalar{false, Bool}(false)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{Inf, Float64}(Inf)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_08b003c8e75344eeb4a35b56e4ccb2fd_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v15 .= Inf
        for v30 = 1:v16
            for v31 = 1:v17
                let v32 = v2[v31,v30]
                    let v33 = v1[v31,v30]
                        let v34 = v0[v31,v30]
                            if !isequal(ifelse(Finch.and(!isequal(v34,Inf),!isequal(v33,ifelse(Finch.and((v32 >= v3[]),(v32 < v4[])),v32,Inf))),ifelse(Finch.and((v32 >= v3[]),(v32 < v4[])),v32,Inf),Inf),Inf)
                                v15[v31,v30] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v34,Inf),!isequal(v33,ifelse(Finch.and((v32 >= v3[]),(v32 < v4[])),v32,Inf))),ifelse(Finch.and((v32 >= v3[]),(v32 < v4[])),v32,Inf),Inf)
                            end
                        end
                    end
                end
            end
        end
        return v0,v5,v1,v6,v15,v7,v8,v9,v10,v11,v12,v4,v3,v13,v2,v14
    end
end)

function kernel_08b003c8e75344eeb4a35b56e4ccb2fd(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v13))
    glam_results = kernel_08b003c8e75344eeb4a35b56e4ccb2fd_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, v16, v17)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 29
# arguments: ##active#19801_use_dense#19837 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#19782_new#19808_alt#19849 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19782_new#19808_in_dense#19852 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#19768_prev#19800 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19782_new#19808 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19801_alt#19832 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19860 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19873 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19801 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19778 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19781 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19767 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#19801_in_dense#19835 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19782_new#19808_alt#19849, ###D_reached#19782_new#19808_in_dense#19852, ##D_bucket#19768_prev#19800, ##D_reached#19782_new#19808, ##active#19801_alt#19832, ##active#19801_in_dense#19835, ##active#19801_use_dense#19837, #G_stored#19860, #G_stored#19873, #active#19801, #bucket#19778, #delta#19766, #hi#19781, #lo#19780, #start#19767, D, G
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{Inf, Float64}(Inf)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_1298b1ed5e314e9cad7a7db2364aa04d_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v16,v0,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

function kernel_1298b1ed5e314e9cad7a7db2364aa04d(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v13))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_results = kernel_1298b1ed5e314e9cad7a7db2364aa04d_scalars(glam_s_v0, v1, glam_s_v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, glam_s_v16)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v16, glam_s_v16)
    return map(x -> x === glam_s_v16 ? v16 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 30
# arguments: #active#19801 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#19780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19781 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#19768_prev#19800 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19782_new#19808_alt#19849 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19782_new#19808_in_dense#19852 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#19782_new#19808 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19801_alt#19832 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#19801_in_dense#19835 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#19860 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19873 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#19778 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19767 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#19809 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19782_new#19808_alt#19849, ###D_reached#19782_new#19808_in_dense#19852, ##D_bucket#19768_prev#19800, ##D_reached#19782_new#19808, ##active#19801_alt#19832, ##active#19801_in_dense#19835, #G_stored#19860, #G_stored#19873, #active#19801, #bucket#19778, #changed#19809, #delta#19766, #hi#19781, #lo#19780, #start#19767, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Scalar{false, Bool}(false)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{Inf, Float64}(Inf)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Scalar{false, Bool}(false)
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_5aec59bca55c4c8fa5d8594eaae61801_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v16 .= false
        for v31 = 1:v17
            for v32 = 1:v18
                let v33 = v1[v32,v31]
                    let v34 = v0[v32,v31]
                        if !isequal(v34,Inf)
                            v4[v32,v31] := ifelse(Finch.and((v33 >= v2[]),(v33 < v3[])),v33,Inf)
                        end
                        v16[] |= !isequal(v34,Inf)
                    end
                end
            end
        end
        return v5,v6,v4,v7,v8,v9,v10,v11,v0,v12,v16,v13,v3,v2,v14,v1,v15
    end
end)

function kernel_5aec59bca55c4c8fa5d8594eaae61801(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v14))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_results = kernel_5aec59bca55c4c8fa5d8594eaae61801_scalars(v0, v1, glam_s_v2, glam_s_v3, v4, v5, glam_s_v6, v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, glam_s_v16, v17, v18)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v16, glam_s_v16)
    return map(x -> x === glam_s_v16 ? v16 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v6 ? v6 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 31
# arguments: ##active#19801_alt#19832 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#19780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19781 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#19768_prev#19800 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19782_new#19808_alt#19849 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19782_new#19808_in_dense#19852 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#19782_new#19808 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19801_in_dense#19835 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#19860 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19873 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19801 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19778 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19767 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#19809 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19782_new#19808_alt#19849, ###D_reached#19782_new#19808_in_dense#19852, ##D_bucket#19768_prev#19800, ##D_reached#19782_new#19808, ##active#19801_alt#19832, ##active#19801_in_dense#19835, #G_stored#19860, #G_stored#19873, #active#19801, #bucket#19778, #changed#19809, #delta#19766, #hi#19781, #lo#19780, #start#19767, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Scalar{false, Bool}(false)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{Inf, Float64}(Inf)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Scalar{false, Bool}(false)
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_a2abfb6819f1414687d9ab54e9ef6fdc_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v16 .= false
        for v31 = 1:v17
            for v32 = 1:v18
                let v33 = v1[v32,v31]
                    let v34 = v0[v32,v31]
                        if !isequal(v34,Inf)
                            v4[v32,v31] := ifelse(Finch.and((v33 >= v2[]),(v33 < v3[])),v33,Inf)
                        end
                        v16[] |= !isequal(v34,Inf)
                    end
                end
            end
        end
        return v5,v6,v4,v7,v0,v8,v9,v10,v11,v12,v16,v13,v3,v2,v14,v1,v15
    end
end)

function kernel_a2abfb6819f1414687d9ab54e9ef6fdc(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v14))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_results = kernel_a2abfb6819f1414687d9ab54e9ef6fdc_scalars(v0, v1, glam_s_v2, glam_s_v3, v4, v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, glam_s_v16, v17, v18)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v16, glam_s_v16)
    return map(x -> x === glam_s_v16 ? v16 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 32
# arguments: ##active#19801_in_dense#19835 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#19782_new#19808_alt#19849 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19782_new#19808_in_dense#19852 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#19782_new#19808 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19801_alt#19832 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19860 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19873 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#19778 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19767 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#19801_in_alt#19848 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19782_new#19808_alt#19849, ###D_reached#19782_new#19808_in_dense#19852, ##D_reached#19782_new#19808, ##active#19801_alt#19832, ##active#19801_in_alt#19848, #G_stored#19860, #G_stored#19873, #bucket#19778, #delta#19766, #start#19767, D, G
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{Inf, Float64}(Inf)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_0c77dcffeae04c5b971c29a51f20dc10_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v2,v3,v4,v12,v5,v6,v7,v8,v9,v10,v11
    end
end)

function kernel_0c77dcffeae04c5b971c29a51f20dc10(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v9))
    glam_s_v12 = Finch.Scalar{false, Bool}(glam_scalar_value(v12))
    glam_results = kernel_0c77dcffeae04c5b971c29a51f20dc10_scalars(glam_s_v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, v11, glam_s_v12)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 33
# arguments: ###D_reached#19782_new#19808_in_dense#19852 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#19782_new#19808_alt#19849 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19782_new#19808 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19801_alt#19832 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19860 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19873 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#19778 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19767 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19782_new#19808_in_alt#19880 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19782_new#19808_alt#19849, ###D_reached#19782_new#19808_in_alt#19880, ##D_reached#19782_new#19808, ##active#19801_alt#19832, #G_stored#19860, #G_stored#19873, #bucket#19778, #delta#19766, #start#19767, D, G
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0, Int64}(0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{Inf, Float64}(Inf)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_55e713e048314cdda505cc48153a9496_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v11,v2,v3,v4,v5,v6,v7,v8,v9,v10
    end
end)

function kernel_55e713e048314cdda505cc48153a9496(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0, Int64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v8))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_results = kernel_55e713e048314cdda505cc48153a9496_scalars(glam_s_v0, v1, v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, glam_s_v11)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 34
# arguments: ###D_reached#19782_new#19808_alt#19849 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#19801_alt#19832 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19860 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19873 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#19778 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19767 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19782_new#19808 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19782_new#19808_nnz_count#19853 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#19782_new#19808_alt#19849, ##D_reached#19782_new#19808, ##active#19801_alt#19832, #G_stored#19860, #G_stored#19873, #bucket#19778, #delta#19766, #start#19767, D, G, ###D_reached#19782_new#19808_nnz_count#19853
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0, Int64}(0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{Inf, Float64}(Inf)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_aaa4e9d903f444b1af81f95cd01c2ee5_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v9 .= Inf
        v10 .= 0
        for v21 = 1:v11
            for v22 = 1:v12
                let v23 = v0[v22,v21]
                    v9[v22,v21] <<Finch.initwrite(Inf)>>= v23
                    v10[] += !isequal(v23,Inf)
                end
            end
        end
        return v0,v9,v1,v2,v3,v4,v5,v6,v7,v8,v10
    end
end)

function kernel_aaa4e9d903f444b1af81f95cd01c2ee5(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v6))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_results = kernel_aaa4e9d903f444b1af81f95cd01c2ee5_scalars(v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, v8, v9, glam_s_v10, v11, v12)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 35
# arguments: #bucket#19778 :: FiberTensorFType(ElementLevelFType(fv=0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #start#19767 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#19766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#19782_new#19808_alt#19849 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19782_new#19808 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19801_alt#19832 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19860 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19873 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #remaining#19779 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#19785 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19782_new#19808_alt#19849, ##D_reached#19782_new#19808, ##active#19801_alt#19832, #G_stored#19860, #G_stored#19873, #bucket#19778, #condition#19785, #delta#19766, #start#19767, D, G
eval(let
        v0 = Finch.Scalar{0, Int64}(0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Scalar{Inf, Float64}(Inf)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Scalar{false, Bool}(false)
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_c6af5f9ae2384e54b2e1186f7d7297db_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v0[] += 1
        v10 .= 0
        for v22 = 1:v12
            for v23 = 1:v13
                let v24 = v1[v23,v22]
                    v10[] += Finch.and((v24 >= (v2[] + (v0[] * v3[]))),!isequal(v24,Inf))
                end
            end
        end
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= (v10[] > 0)
        return v4,v5,v6,v7,v8,v0,v11,v3,v2,v1,v9
    end
end)

function kernel_c6af5f9ae2384e54b2e1186f7d7297db(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v0 = Finch.Scalar{0, Int64}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_results = kernel_c6af5f9ae2384e54b2e1186f7d7297db_scalars(glam_s_v0, v1, glam_s_v2, glam_s_v3, v4, v5, v6, glam_s_v7, glam_s_v8, v9, glam_s_v10, glam_s_v11, v12, v13)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 36
# arguments: #delta#19766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#19768 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #init_arg#19769 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#19770 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#19767 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#19771 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#19774 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: #D_bucket#19768, #G_H#19774, #G_L#19771, #delta#19766, #init_arg#19769, #init_arg#19770, #start#19767, D
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Scalar{0, Int64}(0)
        v4 = Finch.Scalar{0, Int64}(0)
        v5 = Finch.Scalar{Inf, Float64}(Inf)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = 1
        v10 = 1
    Finch.@finch_kernel function kernel_113baf17ffa54d9e9d8391e91f265c0d_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v7 .= Inf
        v8 .= Inf
        for v19 = 1:v9
            for v20 = 1:v10
                let v21 = v1[v20,v19]
                    if !isequal(ifelse(!((v0[] <= v21)),v21,Inf),Inf)
                        v7[v20,v19] <<Finch.initwrite(Inf)>>= ifelse(!((v0[] <= v21)),v21,Inf)
                    end
                    if !isequal(ifelse((v0[] <= v21),v21,Inf),Inf)
                        v8[v20,v19] <<Finch.initwrite(Inf)>>= ifelse((v0[] <= v21),v21,Inf)
                    end
                end
            end
        end
        return v2,v8,v7,v0,v3,v4,v5,v6
    end
end)

function kernel_113baf17ffa54d9e9d8391e91f265c0d(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v5))
    glam_results = kernel_113baf17ffa54d9e9d8391e91f265c0d_scalars(glam_s_v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, v8, v9, v10)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    return map(x -> x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 37
# arguments: #D_bucket#19768 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#19790 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#19774 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19771 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#19766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19767 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19786 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#19787 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#19796 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#19768, #D_reached#19790, #G_H#19774, #G_L#19771, #bucket#19786, #condition#19796, #delta#19766, #start#19767, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{Inf, Float64}(Inf)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_b45d25b593904e92a901c8928012e232_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v7[] := 0
        v8[] := 1
        v9 .= false
        v9[] <<Finch.initwrite(false)>>= (v8[] > 0)
        return v0,v1,v2,v3,v7,v9,v4,v5,v6
    end
end)

function kernel_b45d25b593904e92a901c8928012e232(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9)
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_results = kernel_b45d25b593904e92a901c8928012e232_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, glam_s_v9)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 38
# arguments: #start#19767 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#19786 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19790_new#19816_alt#19898 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19790_new#19816 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19771_stored#19909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19771_stored#19922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19803_alt#19881 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#19774 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19771 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#19788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19789 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19803 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#19768_prev#19802 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #changed#19817 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19803_in_dense#19884 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#19790_new#19816_in_dense#19901 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19803_nnz_count#19885 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#19790_new#19816_alt#19898, ###D_reached#19790_new#19816_in_dense#19901, ##D_bucket#19768_prev#19802, ##D_reached#19790_new#19816, ##G_L#19771_stored#19909, ##G_L#19771_stored#19922, ##active#19803_alt#19881, ##active#19803_in_dense#19884, #G_H#19774, #G_L#19771, #active#19803, #bucket#19786, #changed#19817, #delta#19766, #hi#19789, #lo#19788, #start#19767, D, ##active#19803_nnz_count#19885
eval(let
        v0 = Finch.Scalar{Inf, Float64}(Inf)
        v1 = Finch.Scalar{0, Int64}(0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Scalar{false, Bool}(false)
        v16 = Finch.Scalar{false, Bool}(false)
        v17 = Finch.Scalar{false, Bool}(false)
        v18 = Finch.Scalar{0, Int64}(0)
        v19 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_8bb9e941493542e18e0683041f160558_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v11[] := (v0[] + (v1[] * v2[]))
        v12[] := (v0[] + ((v1[] + 1) * v2[]))
        v13 .= Inf
        v18 .= 0
        v14 .= Inf
        for v35 = 1:v19
            for v36 = 1:v20
                let v37 = v3[v36,v35]
                    v13[v36,v35] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v37 >= v11[]),(v37 < v12[])),v37,Inf)
                    v18[] += !isequal(ifelse(Finch.and((v37 >= v11[]),(v37 < v12[])),v37,Inf),Inf)
                    v14[v36,v35] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v37 >= v11[]),(v37 < v12[])),v37,Inf)
                end
            end
        end
        v15[] := true
        v16[] := true
        v17[] := true
        return v4,v17,v14,v5,v6,v7,v8,v16,v9,v10,v13,v1,v15,v2,v12,v11,v0,v3,v18
    end
end)

function kernel_8bb9e941493542e18e0683041f160558(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20)
    glam_s_v0 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_s_v18 = Finch.Scalar{0, Int64}(glam_scalar_value(v18))
    glam_results = kernel_8bb9e941493542e18e0683041f160558_scalars(glam_s_v0, glam_s_v1, glam_s_v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, glam_s_v16, glam_s_v17, glam_s_v18, v19, v20)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v18, glam_s_v18)
    return map(x -> x === glam_s_v18 ? v18 : x === glam_s_v17 ? v17 : x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 39
# arguments: ##active#19803_stored#19906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19803_stored#19907 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19771_size#19908 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_L#19771_stored#19909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#19790_new#19816_size#19904 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#19790_new#19816_size#19905 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#19790_new#19816_alt#19898 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#19768_prev#19802 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19790_new#19816 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19771_stored#19922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19803_alt#19881 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#19774 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19771 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#19803 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19786 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19789 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19767 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19790_new#19816_est#19910 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#19790_new#19816_use_dense#19903 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19790_new#19816_alt#19898, ###D_reached#19790_new#19816_use_dense#19903, ##D_bucket#19768_prev#19802, ##D_reached#19790_new#19816, ##G_L#19771_stored#19909, ##G_L#19771_stored#19922, ##active#19803_alt#19881, #G_H#19774, #G_L#19771, #active#19803, #bucket#19786, #delta#19766, #hi#19789, #lo#19788, #start#19767, D
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0, Int64}(0)
        v5 = Finch.Scalar{0, Int64}(0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Scalar{0.0, Float64}(0.0)
        v17 = Finch.Scalar{0.0, Float64}(0.0)
        v18 = Finch.Scalar{Inf, Float64}(Inf)
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v20 = Finch.Scalar{0.0, Float64}(0.0)
        v21 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_a8f2cbe2c4e84c0a81602de3df47d0a2_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v20[] := min(((max(v0[],1) * max(min(v1[],v2[]),1)) * max(v3[],1)),(v4[] * v5[]))
        v21[] := (v20[] > (0.04 * (v4[] * v5[])))
        return v6,v21,v7,v8,v3,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19
    end
end)

function kernel_a8f2cbe2c4e84c0a81602de3df47d0a2(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0, Int64}(glam_scalar_value(v5))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v16))
    glam_s_v17 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v17))
    glam_s_v18 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v18))
    glam_s_v20 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v20))
    glam_s_v21 = Finch.Scalar{false, Bool}(glam_scalar_value(v21))
    glam_results = kernel_a8f2cbe2c4e84c0a81602de3df47d0a2_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, v8, glam_s_v9, v10, v11, v12, v13, glam_s_v14, glam_s_v15, glam_s_v16, glam_s_v17, glam_s_v18, v19, glam_s_v20, glam_s_v21)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v18, glam_s_v18)
    glam_scalar_store!(v20, glam_s_v20)
    glam_scalar_store!(v21, glam_s_v21)
    return map(x -> x === glam_s_v21 ? v21 : x === glam_s_v20 ? v20 : x === glam_s_v18 ? v18 : x === glam_s_v17 ? v17 : x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v9 ? v9 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 40
# arguments: #active#19803 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#19771 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19790_new#19816_alt#19898 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#19768_prev#19802 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19771_stored#19909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19771_stored#19922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19803_alt#19881 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#19774 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#19786 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19789 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19767 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19790_new#19816 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19790_new#19816_nnz_count#19902 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#19790_new#19816_alt#19898, ##D_bucket#19768_prev#19802, ##D_reached#19790_new#19816, ##G_L#19771_stored#19909, ##G_L#19771_stored#19922, ##active#19803_alt#19881, #G_H#19774, #G_L#19771, #active#19803, #bucket#19786, #delta#19766, #hi#19789, #lo#19788, #start#19767, D, ###D_reached#19790_new#19816_nnz_count#19902
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{Inf, Float64}(Inf)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = 1
        v17 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_7395d21b99624fbeb39a1545afa50dec_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v19)
        v14 .= Inf
        for v32 = 1:v16
            for v33 = 1:v17
                let v34 = v0[v33,v32]
                    if !isequal(v34,Inf)
                        for v35 = 1:v19
                            v14[v35,v32] <<min>>= (v34 + v1[v35,v33])
                        end
                    end
                end
            end
        end
        v15 .= 0
        for v36 = 1:v16
            for v37 = 1:v19
                v15[] += !isequal(v14[v37,v36],Inf)
            end
        end
        return v2,v3,v14,v4,v5,v6,v7,v1,v0,v8,v9,v10,v11,v12,v13,v15
    end
end)

function kernel_7395d21b99624fbeb39a1545afa50dec(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v19)
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v12))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_results = kernel_7395d21b99624fbeb39a1545afa50dec_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, v16, v17, v19)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v15, glam_s_v15)
    return map(x -> x === glam_s_v15 ? v15 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 41
# arguments: ###D_reached#19790_new#19816_stored#19911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#19790_new#19816_stored#19912 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#19790_new#19816_size#19913 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#19790_new#19816_size#19914 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#19790_new#19816_alt#19898 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#19768_prev#19802 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19790_new#19816 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19771_stored#19909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19771_stored#19922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19803_alt#19881 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#19774 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19771 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#19803 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19786 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19789 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19767 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19790_new#19816_use_dense#19903 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#19790_new#19816_to_sparse#19915 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19790_new#19816_alt#19898, ###D_reached#19790_new#19816_to_sparse#19915, ###D_reached#19790_new#19816_use_dense#19903, ##D_bucket#19768_prev#19802, ##D_reached#19790_new#19816, ##G_L#19771_stored#19909, ##G_L#19771_stored#19922, ##active#19803_alt#19881, #G_H#19774, #G_L#19771, #active#19803, #bucket#19786, #delta#19766, #hi#19789, #lo#19788, #start#19767, D
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Scalar{0, Int64}(0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Scalar{0.0, Float64}(0.0)
        v17 = Finch.Scalar{Inf, Float64}(Inf)
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v19 = Finch.Scalar{false, Bool}(false)
        v20 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_6e094b2ce6324c40b796cf7190f41437_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v19[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v20 .= false
        v20[] <<Finch.initwrite(false)>>= !(v19[])
        return v4,v20,v19,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18
    end
end)

function kernel_6e094b2ce6324c40b796cf7190f41437(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v16))
    glam_s_v17 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v17))
    glam_s_v19 = Finch.Scalar{false, Bool}(glam_scalar_value(v19))
    glam_s_v20 = Finch.Scalar{false, Bool}(glam_scalar_value(v20))
    glam_results = kernel_6e094b2ce6324c40b796cf7190f41437_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, v5, v6, glam_s_v7, glam_s_v8, v9, v10, v11, v12, glam_s_v13, glam_s_v14, glam_s_v15, glam_s_v16, glam_s_v17, v18, glam_s_v19, glam_s_v20)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v19, glam_s_v19)
    glam_scalar_store!(v20, glam_s_v20)
    return map(x -> x === glam_s_v20 ? v20 : x === glam_s_v19 ? v19 : x === glam_s_v17 ? v17 : x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 42
# arguments: ##D_reached#19790_new#19816 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19790_new#19816_use_dense#19903 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#19768_prev#19802 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19771_stored#19909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19771_stored#19922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19803_alt#19881 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#19774 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19771 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#19803 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19786 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19789 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19767 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19790_new#19816_alt#19898 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#19790_new#19816_alt#19898, ###D_reached#19790_new#19816_use_dense#19903, ##D_bucket#19768_prev#19802, ##D_reached#19790_new#19816, ##G_L#19771_stored#19909, ##G_L#19771_stored#19922, ##active#19803_alt#19881, #G_H#19774, #G_L#19771, #active#19803, #bucket#19786, #delta#19766, #hi#19789, #lo#19788, #start#19767, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Scalar{false, Bool}(false)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{Inf, Float64}(Inf)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_a3d5432fe7d44203a0f5a4a527a28d11_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v15 .= Inf
        for v32 = 1:v16
            for v33 = 1:v17
                let v34 = v0[v33,v32]
                    if !isequal(v34,Inf)
                        v15[v33,v32] <<Finch.initwrite(Inf)>>= v34
                    end
                end
            end
        end
        return v15,v1,v2,v0,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

function kernel_a3d5432fe7d44203a0f5a4a527a28d11(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v13))
    glam_results = kernel_a3d5432fe7d44203a0f5a4a527a28d11_scalars(v0, glam_s_v1, v2, glam_s_v3, glam_s_v4, v5, v6, v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, v16, v17)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 43
# arguments: #active#19803 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#19771 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19790_new#19816_use_dense#19903 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#19768_prev#19802 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19790_new#19816 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19771_stored#19909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19771_stored#19922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19803_alt#19881 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#19774 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#19786 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19789 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19767 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19790_new#19816_alt#19898 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#19790_new#19816_alt#19898, ###D_reached#19790_new#19816_use_dense#19903, ##D_bucket#19768_prev#19802, ##D_reached#19790_new#19816, ##G_L#19771_stored#19909, ##G_L#19771_stored#19922, ##active#19803_alt#19881, #G_H#19774, #G_L#19771, #active#19803, #bucket#19786, #delta#19766, #hi#19789, #lo#19788, #start#19767, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{Inf, Float64}(Inf)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = 1
        v17 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_16d36156f3a14a7a8c249fd4f2bc86d9_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v19)
        v15 .= Inf
        for v32 = 1:v16
            for v33 = 1:v17
                let v34 = v0[v33,v32]
                    if !isequal(v34,Inf)
                        for v35 = 1:v19
                            let v36 = v1[v35,v33]
                                if !isequal((v34 + v36),Inf)
                                    v15[v35,v32] <<min>>= (v34 + v36)
                                end
                            end
                        end
                    end
                end
            end
        end
        return v15,v2,v3,v4,v5,v6,v7,v8,v1,v0,v9,v10,v11,v12,v13,v14
    end
end)

function kernel_16d36156f3a14a7a8c249fd4f2bc86d9(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v19)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v13))
    glam_results = kernel_16d36156f3a14a7a8c249fd4f2bc86d9_scalars(v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, v16, v17, v19)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 44
# arguments: ###D_reached#19790_new#19816_use_dense#19903 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#19790_new#19816_alt#19898 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#19768_prev#19802 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19790_new#19816 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19771_stored#19909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19771_stored#19922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19803_alt#19881 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#19774 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19771 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#19803 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19786 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19789 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19767 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19790_new#19816_in_dense#19901 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19790_new#19816_alt#19898, ###D_reached#19790_new#19816_in_dense#19901, ##D_bucket#19768_prev#19802, ##D_reached#19790_new#19816, ##G_L#19771_stored#19909, ##G_L#19771_stored#19922, ##active#19803_alt#19881, #G_H#19774, #G_L#19771, #active#19803, #bucket#19786, #delta#19766, #hi#19789, #lo#19788, #start#19767, D
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{Inf, Float64}(Inf)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_23f869686dfe4dfa9d44d97e5a588e48_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= v0[]
        return v1,v16,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

function kernel_23f869686dfe4dfa9d44d97e5a588e48(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v14))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_results = kernel_23f869686dfe4dfa9d44d97e5a588e48_scalars(glam_s_v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, v7, v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, glam_s_v16)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v16, glam_s_v16)
    return map(x -> x === glam_s_v16 ? v16 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 45
# arguments: ###active#19803_alt#19881_size#19919 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#19803_alt#19881_stored#19920 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19771_size#19921 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_L#19771_stored#19922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#19790_new#19816_size#19917 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#19790_new#19816_size#19918 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#19790_new#19816_alt#19898 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#19768_prev#19802 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19790_new#19816 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19771_stored#19909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19803_alt#19881 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#19774 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19771 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#19803 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19786 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19789 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19767 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19790_new#19816_est#19923 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#19790_new#19816_use_dense#19916 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19790_new#19816_alt#19898, ###D_reached#19790_new#19816_use_dense#19916, ##D_bucket#19768_prev#19802, ##D_reached#19790_new#19816, ##G_L#19771_stored#19909, ##G_L#19771_stored#19922, ##active#19803_alt#19881, #G_H#19774, #G_L#19771, #active#19803, #bucket#19786, #delta#19766, #hi#19789, #lo#19788, #start#19767, D
eval(let
        v0 = Finch.Scalar{0, Int64}(0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0, Int64}(0)
        v5 = Finch.Scalar{0, Int64}(0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Scalar{0.0, Float64}(0.0)
        v17 = Finch.Scalar{0.0, Float64}(0.0)
        v18 = Finch.Scalar{Inf, Float64}(Inf)
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v20 = Finch.Scalar{0.0, Float64}(0.0)
        v21 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_b8818511bb8b4876bf2eb978f42fcd1c_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v20[] := min(((max(v0[],1) * max(min(v1[],v2[]),1)) * max(v3[],1)),(v4[] * v5[]))
        v21[] := (v20[] > (0.04 * (v4[] * v5[])))
        return v6,v21,v7,v8,v9,v3,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19
    end
end)

function kernel_b8818511bb8b4876bf2eb978f42fcd1c(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21)
    glam_s_v0 = Finch.Scalar{0, Int64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0, Int64}(glam_scalar_value(v5))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v16))
    glam_s_v17 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v17))
    glam_s_v18 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v18))
    glam_s_v20 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v20))
    glam_s_v21 = Finch.Scalar{false, Bool}(glam_scalar_value(v21))
    glam_results = kernel_b8818511bb8b4876bf2eb978f42fcd1c_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, v8, glam_s_v9, v10, v11, v12, v13, glam_s_v14, glam_s_v15, glam_s_v16, glam_s_v17, glam_s_v18, v19, glam_s_v20, glam_s_v21)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v18, glam_s_v18)
    glam_scalar_store!(v20, glam_s_v20)
    glam_scalar_store!(v21, glam_s_v21)
    return map(x -> x === glam_s_v21 ? v21 : x === glam_s_v20 ? v20 : x === glam_s_v18 ? v18 : x === glam_s_v17 ? v17 : x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v9 ? v9 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 46
# arguments: ##active#19803_alt#19881 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_L#19771 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19790_new#19816_alt#19898 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#19768_prev#19802 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19771_stored#19909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19771_stored#19922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#19774 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#19803 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19786 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19789 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19767 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19790_new#19816 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19790_new#19816_nnz_count#19902 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#19790_new#19816_alt#19898, ##D_bucket#19768_prev#19802, ##D_reached#19790_new#19816, ##G_L#19771_stored#19909, ##G_L#19771_stored#19922, ##active#19803_alt#19881, #G_H#19774, #G_L#19771, #active#19803, #bucket#19786, #delta#19766, #hi#19789, #lo#19788, #start#19767, D, ###D_reached#19790_new#19816_nnz_count#19902
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{Inf, Float64}(Inf)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = 1
        v17 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_76f63c52df8e44a9bdacac3fde3efdd0_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v19)
        v14 .= Inf
        for v32 = 1:v16
            for v33 = 1:v17
                let v34 = v0[v33,v32]
                    if !isequal(v34,Inf)
                        for v35 = 1:v19
                            v14[v35,v32] <<min>>= (v34 + v1[v35,v33])
                        end
                    end
                end
            end
        end
        v15 .= 0
        for v36 = 1:v16
            for v37 = 1:v19
                v15[] += !isequal(v14[v37,v36],Inf)
            end
        end
        return v2,v3,v14,v4,v5,v0,v6,v1,v7,v8,v9,v10,v11,v12,v13,v15
    end
end)

function kernel_76f63c52df8e44a9bdacac3fde3efdd0(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v19)
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v12))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_results = kernel_76f63c52df8e44a9bdacac3fde3efdd0_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, v16, v17, v19)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v15, glam_s_v15)
    return map(x -> x === glam_s_v15 ? v15 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 47
# arguments: ###D_reached#19790_new#19816_stored#19924 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#19790_new#19816_stored#19925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#19790_new#19816_size#19926 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#19790_new#19816_size#19927 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#19790_new#19816_alt#19898 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#19768_prev#19802 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19790_new#19816 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19771_stored#19909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19771_stored#19922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19803_alt#19881 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#19774 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19771 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#19803 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19786 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19789 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19767 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19790_new#19816_use_dense#19916 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#19790_new#19816_to_sparse#19928 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19790_new#19816_alt#19898, ###D_reached#19790_new#19816_to_sparse#19928, ###D_reached#19790_new#19816_use_dense#19916, ##D_bucket#19768_prev#19802, ##D_reached#19790_new#19816, ##G_L#19771_stored#19909, ##G_L#19771_stored#19922, ##active#19803_alt#19881, #G_H#19774, #G_L#19771, #active#19803, #bucket#19786, #delta#19766, #hi#19789, #lo#19788, #start#19767, D
# reuses kernel_6e094b2ce6324c40b796cf7190f41437

# block kernel 48
# arguments: ##D_reached#19790_new#19816 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19790_new#19816_use_dense#19916 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#19768_prev#19802 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19771_stored#19909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19771_stored#19922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19803_alt#19881 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#19774 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19771 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#19803 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19786 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19789 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19767 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19790_new#19816_alt#19898 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#19790_new#19816_alt#19898, ###D_reached#19790_new#19816_use_dense#19916, ##D_bucket#19768_prev#19802, ##D_reached#19790_new#19816, ##G_L#19771_stored#19909, ##G_L#19771_stored#19922, ##active#19803_alt#19881, #G_H#19774, #G_L#19771, #active#19803, #bucket#19786, #delta#19766, #hi#19789, #lo#19788, #start#19767, D
# reuses kernel_a3d5432fe7d44203a0f5a4a527a28d11

# block kernel 49
# arguments: ##active#19803_alt#19881 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_L#19771 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19790_new#19816_use_dense#19916 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#19768_prev#19802 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19790_new#19816 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19771_stored#19909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19771_stored#19922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#19774 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#19803 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19786 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19789 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19767 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19790_new#19816_alt#19898 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#19790_new#19816_alt#19898, ###D_reached#19790_new#19816_use_dense#19916, ##D_bucket#19768_prev#19802, ##D_reached#19790_new#19816, ##G_L#19771_stored#19909, ##G_L#19771_stored#19922, ##active#19803_alt#19881, #G_H#19774, #G_L#19771, #active#19803, #bucket#19786, #delta#19766, #hi#19789, #lo#19788, #start#19767, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{Inf, Float64}(Inf)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = 1
        v17 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_a4e2e0a5f194499397a9eea01eabb905_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v19)
        v15 .= Inf
        for v32 = 1:v16
            for v33 = 1:v17
                let v34 = v0[v33,v32]
                    if !isequal(v34,Inf)
                        for v35 = 1:v19
                            let v36 = v1[v35,v33]
                                if !isequal((v34 + v36),Inf)
                                    v15[v35,v32] <<min>>= (v34 + v36)
                                end
                            end
                        end
                    end
                end
            end
        end
        return v15,v2,v3,v4,v5,v6,v0,v7,v1,v8,v9,v10,v11,v12,v13,v14
    end
end)

function kernel_a4e2e0a5f194499397a9eea01eabb905(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v19)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v13))
    glam_results = kernel_a4e2e0a5f194499397a9eea01eabb905_scalars(v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, v16, v17, v19)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 50
# arguments: ###D_reached#19790_new#19816_use_dense#19916 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#19790_new#19816_alt#19898 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#19768_prev#19802 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19790_new#19816 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19771_stored#19909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19771_stored#19922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19803_alt#19881 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#19774 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19771 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#19803 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19786 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19789 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19767 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19790_new#19816_in_dense#19901 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19790_new#19816_alt#19898, ###D_reached#19790_new#19816_in_dense#19901, ##D_bucket#19768_prev#19802, ##D_reached#19790_new#19816, ##G_L#19771_stored#19909, ##G_L#19771_stored#19922, ##active#19803_alt#19881, #G_H#19774, #G_L#19771, #active#19803, #bucket#19786, #delta#19766, #hi#19789, #lo#19788, #start#19767, D
# reuses kernel_23f869686dfe4dfa9d44d97e5a588e48

# block kernel 51
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19790_new#19816 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19790_new#19816_alt#19898 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19790_new#19816_in_dense#19901 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#19768_prev#19802 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19771_stored#19909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19771_stored#19922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19803_alt#19881 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#19774 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19771 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#19803 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19786 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19789 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19767 :: FiberTensorFType(ElementLevelFType(fv=inf))
# produces: ###D_reached#19790_new#19816_alt#19898, ###D_reached#19790_new#19816_in_dense#19901, ##D_bucket#19768_prev#19802, ##D_reached#19790_new#19816, ##G_L#19771_stored#19909, ##G_L#19771_stored#19922, ##active#19803_alt#19881, #G_H#19774, #G_L#19771, #active#19803, #bucket#19786, #delta#19766, #hi#19789, #lo#19788, #start#19767, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{Inf, Float64}(Inf)
        v16 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_d31c7a6683814a99ae05c310a747155c_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        for v32 = 1:v16
            for v33 = 1:v17
                v0[v33,v32] <<min>>= v1[v33,v32]
            end
        end
        return v2,v3,v4,v1,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v0
    end
end)

function kernel_d31c7a6683814a99ae05c310a747155c(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v15))
    glam_results = kernel_d31c7a6683814a99ae05c310a747155c_scalars(v0, v1, v2, glam_s_v3, v4, glam_s_v5, glam_s_v6, v7, v8, v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    return map(x -> x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 52
# arguments: ###D_reached#19790_new#19816_stored#19889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#19790_new#19816_stored#19890 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19803_size#19887 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#19803_size#19888 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#19790_new#19816_alt#19898 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19790_new#19816_in_dense#19901 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#19768_prev#19802 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19790_new#19816 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19771_stored#19909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19771_stored#19922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19803_alt#19881 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#19774 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19771 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#19803 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19786 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19789 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19767 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19803_est#19891 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19803_use_dense#19886 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19790_new#19816_alt#19898, ###D_reached#19790_new#19816_in_dense#19901, ##D_bucket#19768_prev#19802, ##D_reached#19790_new#19816, ##G_L#19771_stored#19909, ##G_L#19771_stored#19922, ##active#19803_alt#19881, ##active#19803_use_dense#19886, #G_H#19774, #G_L#19771, #active#19803, #bucket#19786, #delta#19766, #hi#19789, #lo#19788, #start#19767, D
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Scalar{0, Int64}(0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Scalar{0.0, Float64}(0.0)
        v17 = Finch.Scalar{0.0, Float64}(0.0)
        v18 = Finch.Scalar{Inf, Float64}(Inf)
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v20 = Finch.Scalar{0.0, Float64}(0.0)
        v21 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_71748935d51b4ddf832cfe95777c9210_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v20[] := min((v0[] * v1[]),(v2[] * v3[]))
        v21[] := (v20[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v6,v7,v8,v9,v10,v21,v11,v12,v13,v14,v15,v16,v17,v18,v19
    end
end)

function kernel_71748935d51b4ddf832cfe95777c9210(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v16))
    glam_s_v17 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v17))
    glam_s_v18 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v18))
    glam_s_v20 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v20))
    glam_s_v21 = Finch.Scalar{false, Bool}(glam_scalar_value(v21))
    glam_results = kernel_71748935d51b4ddf832cfe95777c9210_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, glam_s_v5, v6, v7, glam_s_v8, glam_s_v9, v10, v11, v12, v13, glam_s_v14, glam_s_v15, glam_s_v16, glam_s_v17, glam_s_v18, v19, glam_s_v20, glam_s_v21)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v18, glam_s_v18)
    glam_scalar_store!(v20, glam_s_v20)
    glam_scalar_store!(v21, glam_s_v21)
    return map(x -> x === glam_s_v21 ? v21 : x === glam_s_v20 ? v20 : x === glam_s_v18 ? v18 : x === glam_s_v17 ? v17 : x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 53
# arguments: ##D_reached#19790_new#19816 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#19768_prev#19802 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#19788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19789 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#19790_new#19816_alt#19898 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19790_new#19816_in_dense#19901 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_L#19771_stored#19909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19771_stored#19922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19803_alt#19881 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#19774 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19771 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#19786 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19767 :: FiberTensorFType(ElementLevelFType(fv=inf)), #active#19803 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19803_nnz_count#19885 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#19790_new#19816_alt#19898, ###D_reached#19790_new#19816_in_dense#19901, ##D_bucket#19768_prev#19802, ##D_reached#19790_new#19816, ##G_L#19771_stored#19909, ##G_L#19771_stored#19922, ##active#19803_alt#19881, #G_H#19774, #G_L#19771, #active#19803, #bucket#19786, #delta#19766, #hi#19789, #lo#19788, #start#19767, D, ##active#19803_nnz_count#19885
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{Inf, Float64}(Inf)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Scalar{0, Int64}(0)
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_6e2c81e50be04b45b8a26d9b49deddb5_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v15 .= Inf
        v16 .= 0
        for v33 = 1:v17
            for v34 = 1:v18
                let v35 = v2[v34,v33]
                    let v36 = v1[v34,v33]
                        let v37 = v0[v34,v33]
                            v15[v34,v33] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v37,Inf),!isequal(v36,ifelse(Finch.and((v35 >= v3[]),(v35 < v4[])),v35,Inf))),ifelse(Finch.and((v35 >= v3[]),(v35 < v4[])),v35,Inf),Inf)
                            v16[] += !isequal(ifelse(Finch.and(!isequal(v37,Inf),!isequal(v36,ifelse(Finch.and((v35 >= v3[]),(v35 < v4[])),v35,Inf))),ifelse(Finch.and((v35 >= v3[]),(v35 < v4[])),v35,Inf),Inf),Inf)
                        end
                    end
                end
            end
        end
        return v5,v6,v1,v0,v7,v8,v9,v10,v11,v15,v12,v13,v4,v3,v14,v2,v16
    end
end)

function kernel_6e2c81e50be04b45b8a26d9b49deddb5(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v14))
    glam_s_v16 = Finch.Scalar{0, Int64}(glam_scalar_value(v16))
    glam_results = kernel_6e2c81e50be04b45b8a26d9b49deddb5_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, glam_s_v16, v17, v18)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v16, glam_s_v16)
    return map(x -> x === glam_s_v16 ? v16 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 54
# arguments: ##active#19803_stored#19892 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19803_stored#19893 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19803_size#19894 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#19803_size#19895 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#19790_new#19816_alt#19898 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19790_new#19816_in_dense#19901 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#19768_prev#19802 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19790_new#19816 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19771_stored#19909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19771_stored#19922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19803_alt#19881 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#19774 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19771 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#19803 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19786 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19789 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19767 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19803_use_dense#19886 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19803_to_sparse#19896 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19790_new#19816_alt#19898, ###D_reached#19790_new#19816_in_dense#19901, ##D_bucket#19768_prev#19802, ##D_reached#19790_new#19816, ##G_L#19771_stored#19909, ##G_L#19771_stored#19922, ##active#19803_alt#19881, ##active#19803_to_sparse#19896, ##active#19803_use_dense#19886, #G_H#19774, #G_L#19771, #active#19803, #bucket#19786, #delta#19766, #hi#19789, #lo#19788, #start#19767, D
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Scalar{0, Int64}(0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Scalar{0.0, Float64}(0.0)
        v17 = Finch.Scalar{0.0, Float64}(0.0)
        v18 = Finch.Scalar{Inf, Float64}(Inf)
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v20 = Finch.Scalar{false, Bool}(false)
        v21 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_79cb6aee81dd453eb7f8a69808dc4211_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v20[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v21 .= false
        v21[] <<Finch.initwrite(false)>>= !(v20[])
        return v4,v5,v6,v7,v8,v9,v10,v21,v20,v11,v12,v13,v14,v15,v16,v17,v18,v19
    end
end)

function kernel_79cb6aee81dd453eb7f8a69808dc4211(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v16))
    glam_s_v17 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v17))
    glam_s_v18 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v18))
    glam_s_v20 = Finch.Scalar{false, Bool}(glam_scalar_value(v20))
    glam_s_v21 = Finch.Scalar{false, Bool}(glam_scalar_value(v21))
    glam_results = kernel_79cb6aee81dd453eb7f8a69808dc4211_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, glam_s_v5, v6, v7, glam_s_v8, glam_s_v9, v10, v11, v12, v13, glam_s_v14, glam_s_v15, glam_s_v16, glam_s_v17, glam_s_v18, v19, glam_s_v20, glam_s_v21)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v18, glam_s_v18)
    glam_scalar_store!(v20, glam_s_v20)
    glam_scalar_store!(v21, glam_s_v21)
    return map(x -> x === glam_s_v21 ? v21 : x === glam_s_v20 ? v20 : x === glam_s_v18 ? v18 : x === glam_s_v17 ? v17 : x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 55
# arguments: #active#19803 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19790_new#19816_alt#19898 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19790_new#19816_in_dense#19901 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#19768_prev#19802 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19790_new#19816 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19771_stored#19909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19771_stored#19922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19803_use_dense#19886 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#19774 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19771 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#19786 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19789 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19767 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19803_alt#19881 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#19790_new#19816_alt#19898, ###D_reached#19790_new#19816_in_dense#19901, ##D_bucket#19768_prev#19802, ##D_reached#19790_new#19816, ##G_L#19771_stored#19909, ##G_L#19771_stored#19922, ##active#19803_alt#19881, ##active#19803_use_dense#19886, #G_H#19774, #G_L#19771, #active#19803, #bucket#19786, #delta#19766, #hi#19789, #lo#19788, #start#19767, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{false, Bool}(false)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{Inf, Float64}(Inf)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_b044ee497117411d9a54dd0bdfe04a4b_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v16 .= Inf
        for v33 = 1:v17
            for v34 = 1:v18
                let v35 = v0[v34,v33]
                    if !isequal(v35,Inf)
                        v16[v34,v33] <<Finch.initwrite(Inf)>>= v35
                    end
                end
            end
        end
        return v1,v2,v3,v4,v5,v6,v16,v7,v8,v9,v0,v10,v11,v12,v13,v14,v15
    end
end)

function kernel_b044ee497117411d9a54dd0bdfe04a4b(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v14))
    glam_results = kernel_b044ee497117411d9a54dd0bdfe04a4b_scalars(v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, v16, v17, v18)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    return map(x -> x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 56
# arguments: ##D_reached#19790_new#19816 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#19768_prev#19802 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#19788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19789 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#19790_new#19816_alt#19898 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19790_new#19816_in_dense#19901 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_L#19771_stored#19909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19771_stored#19922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19803_use_dense#19886 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#19774 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19771 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#19803 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19786 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19767 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##active#19803_alt#19881 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#19790_new#19816_alt#19898, ###D_reached#19790_new#19816_in_dense#19901, ##D_bucket#19768_prev#19802, ##D_reached#19790_new#19816, ##G_L#19771_stored#19909, ##G_L#19771_stored#19922, ##active#19803_alt#19881, ##active#19803_use_dense#19886, #G_H#19774, #G_L#19771, #active#19803, #bucket#19786, #delta#19766, #hi#19789, #lo#19788, #start#19767, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{false, Bool}(false)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{Inf, Float64}(Inf)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_87343466f1694070840ae9b1bedd3c04_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v16 .= Inf
        for v33 = 1:v17
            for v34 = 1:v18
                let v35 = v2[v34,v33]
                    let v36 = v1[v34,v33]
                        let v37 = v0[v34,v33]
                            if !isequal(ifelse(Finch.and(!isequal(v37,Inf),!isequal(v36,ifelse(Finch.and((v35 >= v3[]),(v35 < v4[])),v35,Inf))),ifelse(Finch.and((v35 >= v3[]),(v35 < v4[])),v35,Inf),Inf),Inf)
                                v16[v34,v33] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v37,Inf),!isequal(v36,ifelse(Finch.and((v35 >= v3[]),(v35 < v4[])),v35,Inf))),ifelse(Finch.and((v35 >= v3[]),(v35 < v4[])),v35,Inf),Inf)
                            end
                        end
                    end
                end
            end
        end
        return v5,v6,v1,v0,v7,v8,v16,v9,v10,v11,v12,v13,v14,v4,v3,v15,v2
    end
end)

function kernel_87343466f1694070840ae9b1bedd3c04(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v15))
    glam_results = kernel_87343466f1694070840ae9b1bedd3c04_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, v11, v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17, v18)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    return map(x -> x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 57
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19790_new#19816_alt#19898 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19790_new#19816_in_dense#19901 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#19768_prev#19802 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19790_new#19816 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19771_stored#19909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19771_stored#19922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19803_alt#19881 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#19774 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19771 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#19803 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19786 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19789 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19767 :: FiberTensorFType(ElementLevelFType(fv=inf))
# produces: ###D_reached#19790_new#19816_alt#19898, ###D_reached#19790_new#19816_in_dense#19901, ##D_bucket#19768_prev#19802, ##D_reached#19790_new#19816, ##G_L#19771_stored#19909, ##G_L#19771_stored#19922, ##active#19803_alt#19881, #G_H#19774, #G_L#19771, #active#19803, #bucket#19786, #delta#19766, #hi#19789, #lo#19788, #start#19767, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{Inf, Float64}(Inf)
        v16 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_79a3f8cd3d5e401993b6a100d7416523_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        for v32 = 1:v16
            for v33 = 1:v17
                v0[v33,v32] <<min>>= v1[v33,v32]
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v0
    end
end)

function kernel_79a3f8cd3d5e401993b6a100d7416523(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v15))
    glam_results = kernel_79a3f8cd3d5e401993b6a100d7416523_scalars(v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, v7, v8, v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    return map(x -> x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 58
# arguments: ###D_reached#19790_new#19816_stored#19889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#19790_new#19816_stored#19890 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19803_size#19887 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#19803_size#19888 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#19790_new#19816_alt#19898 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19790_new#19816_in_dense#19901 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#19768_prev#19802 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19790_new#19816 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19771_stored#19909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19771_stored#19922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19803_alt#19881 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#19774 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19771 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#19803 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19786 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19789 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19767 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19803_est#19891 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19803_use_dense#19886 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19790_new#19816_alt#19898, ###D_reached#19790_new#19816_in_dense#19901, ##D_bucket#19768_prev#19802, ##D_reached#19790_new#19816, ##G_L#19771_stored#19909, ##G_L#19771_stored#19922, ##active#19803_alt#19881, ##active#19803_use_dense#19886, #G_H#19774, #G_L#19771, #active#19803, #bucket#19786, #delta#19766, #hi#19789, #lo#19788, #start#19767, D
# reuses kernel_71748935d51b4ddf832cfe95777c9210

# block kernel 59
# arguments: ###D_reached#19790_new#19816_alt#19898 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#19768_prev#19802 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#19788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19789 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#19790_new#19816_in_dense#19901 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#19790_new#19816 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19771_stored#19909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19771_stored#19922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19803_alt#19881 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#19774 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19771 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#19786 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19767 :: FiberTensorFType(ElementLevelFType(fv=inf)), #active#19803 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19803_nnz_count#19885 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#19790_new#19816_alt#19898, ###D_reached#19790_new#19816_in_dense#19901, ##D_bucket#19768_prev#19802, ##D_reached#19790_new#19816, ##G_L#19771_stored#19909, ##G_L#19771_stored#19922, ##active#19803_alt#19881, #G_H#19774, #G_L#19771, #active#19803, #bucket#19786, #delta#19766, #hi#19789, #lo#19788, #start#19767, D, ##active#19803_nnz_count#19885
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{Inf, Float64}(Inf)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Scalar{0, Int64}(0)
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_d8f367a0cd3e4f188c7ad6e30af557cc_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v15 .= Inf
        v16 .= 0
        for v33 = 1:v17
            for v34 = 1:v18
                let v35 = v2[v34,v33]
                    let v36 = v1[v34,v33]
                        let v37 = v0[v34,v33]
                            v15[v34,v33] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v37,Inf),!isequal(v36,ifelse(Finch.and((v35 >= v3[]),(v35 < v4[])),v35,Inf))),ifelse(Finch.and((v35 >= v3[]),(v35 < v4[])),v35,Inf),Inf)
                            v16[] += !isequal(ifelse(Finch.and(!isequal(v37,Inf),!isequal(v36,ifelse(Finch.and((v35 >= v3[]),(v35 < v4[])),v35,Inf))),ifelse(Finch.and((v35 >= v3[]),(v35 < v4[])),v35,Inf),Inf),Inf)
                        end
                    end
                end
            end
        end
        return v0,v5,v1,v6,v7,v8,v9,v10,v11,v15,v12,v13,v4,v3,v14,v2,v16
    end
end)

function kernel_d8f367a0cd3e4f188c7ad6e30af557cc(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v14))
    glam_s_v16 = Finch.Scalar{0, Int64}(glam_scalar_value(v16))
    glam_results = kernel_d8f367a0cd3e4f188c7ad6e30af557cc_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, v9, v10, v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, glam_s_v16, v17, v18)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v16, glam_s_v16)
    return map(x -> x === glam_s_v16 ? v16 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 60
# arguments: ##active#19803_stored#19892 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19803_stored#19893 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19803_size#19894 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#19803_size#19895 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#19790_new#19816_alt#19898 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19790_new#19816_in_dense#19901 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#19768_prev#19802 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19790_new#19816 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19771_stored#19909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19771_stored#19922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19803_alt#19881 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#19774 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19771 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#19803 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19786 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19789 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19767 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19803_use_dense#19886 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19803_to_sparse#19896 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19790_new#19816_alt#19898, ###D_reached#19790_new#19816_in_dense#19901, ##D_bucket#19768_prev#19802, ##D_reached#19790_new#19816, ##G_L#19771_stored#19909, ##G_L#19771_stored#19922, ##active#19803_alt#19881, ##active#19803_to_sparse#19896, ##active#19803_use_dense#19886, #G_H#19774, #G_L#19771, #active#19803, #bucket#19786, #delta#19766, #hi#19789, #lo#19788, #start#19767, D
# reuses kernel_79cb6aee81dd453eb7f8a69808dc4211

# block kernel 61
# arguments: #active#19803 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19790_new#19816_alt#19898 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19790_new#19816_in_dense#19901 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#19768_prev#19802 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19790_new#19816 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19771_stored#19909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19771_stored#19922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19803_use_dense#19886 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#19774 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19771 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#19786 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19789 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19767 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19803_alt#19881 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#19790_new#19816_alt#19898, ###D_reached#19790_new#19816_in_dense#19901, ##D_bucket#19768_prev#19802, ##D_reached#19790_new#19816, ##G_L#19771_stored#19909, ##G_L#19771_stored#19922, ##active#19803_alt#19881, ##active#19803_use_dense#19886, #G_H#19774, #G_L#19771, #active#19803, #bucket#19786, #delta#19766, #hi#19789, #lo#19788, #start#19767, D
# reuses kernel_b044ee497117411d9a54dd0bdfe04a4b

# block kernel 62
# arguments: ###D_reached#19790_new#19816_alt#19898 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#19768_prev#19802 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#19788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19789 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#19790_new#19816_in_dense#19901 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#19790_new#19816 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19771_stored#19909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19771_stored#19922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19803_use_dense#19886 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#19774 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19771 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#19803 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19786 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19767 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##active#19803_alt#19881 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#19790_new#19816_alt#19898, ###D_reached#19790_new#19816_in_dense#19901, ##D_bucket#19768_prev#19802, ##D_reached#19790_new#19816, ##G_L#19771_stored#19909, ##G_L#19771_stored#19922, ##active#19803_alt#19881, ##active#19803_use_dense#19886, #G_H#19774, #G_L#19771, #active#19803, #bucket#19786, #delta#19766, #hi#19789, #lo#19788, #start#19767, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{false, Bool}(false)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{Inf, Float64}(Inf)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_c8a9b90e584c47d0aa8a771eaca590d0_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v16 .= Inf
        for v33 = 1:v17
            for v34 = 1:v18
                let v35 = v2[v34,v33]
                    let v36 = v1[v34,v33]
                        let v37 = v0[v34,v33]
                            if !isequal(ifelse(Finch.and(!isequal(v37,Inf),!isequal(v36,ifelse(Finch.and((v35 >= v3[]),(v35 < v4[])),v35,Inf))),ifelse(Finch.and((v35 >= v3[]),(v35 < v4[])),v35,Inf),Inf),Inf)
                                v16[v34,v33] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v37,Inf),!isequal(v36,ifelse(Finch.and((v35 >= v3[]),(v35 < v4[])),v35,Inf))),ifelse(Finch.and((v35 >= v3[]),(v35 < v4[])),v35,Inf),Inf)
                            end
                        end
                    end
                end
            end
        end
        return v0,v5,v1,v6,v7,v8,v16,v9,v10,v11,v12,v13,v14,v4,v3,v15,v2
    end
end)

function kernel_c8a9b90e584c47d0aa8a771eaca590d0(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v15))
    glam_results = kernel_c8a9b90e584c47d0aa8a771eaca590d0_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, v11, v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17, v18)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    return map(x -> x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 63
# arguments: ##active#19803_use_dense#19886 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#19790_new#19816_alt#19898 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19790_new#19816_in_dense#19901 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#19768_prev#19802 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19790_new#19816 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19771_stored#19909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19771_stored#19922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19803_alt#19881 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#19774 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19771 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#19803 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19786 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19789 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19767 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19803_in_dense#19884 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19790_new#19816_alt#19898, ###D_reached#19790_new#19816_in_dense#19901, ##D_bucket#19768_prev#19802, ##D_reached#19790_new#19816, ##G_L#19771_stored#19909, ##G_L#19771_stored#19922, ##active#19803_alt#19881, ##active#19803_in_dense#19884, ##active#19803_use_dense#19886, #G_H#19774, #G_L#19771, #active#19803, #bucket#19786, #delta#19766, #hi#19789, #lo#19788, #start#19767, D
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{Inf, Float64}(Inf)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v17 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_a31a7cf89d6b46af97b6b4e5ea13849f_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v17,v0,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

function kernel_a31a7cf89d6b46af97b6b4e5ea13849f(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v15))
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_results = kernel_a31a7cf89d6b46af97b6b4e5ea13849f_scalars(glam_s_v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, v7, v8, v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, glam_s_v17)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v17, glam_s_v17)
    return map(x -> x === glam_s_v17 ? v17 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 64
# arguments: #active#19803 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#19788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19789 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#19768_prev#19802 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19790_new#19816_alt#19898 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19790_new#19816_in_dense#19901 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#19790_new#19816 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19771_stored#19909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19771_stored#19922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19803_alt#19881 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#19803_in_dense#19884 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#19774 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19771 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#19786 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19767 :: FiberTensorFType(ElementLevelFType(fv=inf)), #changed#19817 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19790_new#19816_alt#19898, ###D_reached#19790_new#19816_in_dense#19901, ##D_bucket#19768_prev#19802, ##D_reached#19790_new#19816, ##G_L#19771_stored#19909, ##G_L#19771_stored#19922, ##active#19803_alt#19881, ##active#19803_in_dense#19884, #G_H#19774, #G_L#19771, #active#19803, #bucket#19786, #changed#19817, #delta#19766, #hi#19789, #lo#19788, #start#19767, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Scalar{false, Bool}(false)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Scalar{Inf, Float64}(Inf)
        v17 = Finch.Scalar{false, Bool}(false)
        v18 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_b4efdc07ec1443208a19bf112e11bbdf_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v17 .= false
        for v34 = 1:v18
            for v35 = 1:v19
                let v36 = v1[v35,v34]
                    let v37 = v0[v35,v34]
                        if !isequal(v37,Inf)
                            v4[v35,v34] := ifelse(Finch.and((v36 >= v2[]),(v36 < v3[])),v36,Inf)
                        end
                        v17[] |= !isequal(v37,Inf)
                    end
                end
            end
        end
        return v5,v6,v4,v7,v8,v9,v10,v11,v12,v13,v0,v14,v17,v15,v3,v2,v16,v1
    end
end)

function kernel_b4efdc07ec1443208a19bf112e11bbdf(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19)
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v16))
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_results = kernel_b4efdc07ec1443208a19bf112e11bbdf_scalars(v0, v1, glam_s_v2, glam_s_v3, v4, v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, v10, glam_s_v11, v12, v13, glam_s_v14, glam_s_v15, glam_s_v16, glam_s_v17, v18, v19)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v17, glam_s_v17)
    return map(x -> x === glam_s_v17 ? v17 : x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v11 ? v11 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 65
# arguments: ##active#19803_alt#19881 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#19788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19789 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#19768_prev#19802 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19790_new#19816_alt#19898 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19790_new#19816_in_dense#19901 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#19790_new#19816 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19771_stored#19909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19771_stored#19922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19803_in_dense#19884 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#19774 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19771 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#19803 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19786 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19767 :: FiberTensorFType(ElementLevelFType(fv=inf)), #changed#19817 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19790_new#19816_alt#19898, ###D_reached#19790_new#19816_in_dense#19901, ##D_bucket#19768_prev#19802, ##D_reached#19790_new#19816, ##G_L#19771_stored#19909, ##G_L#19771_stored#19922, ##active#19803_alt#19881, ##active#19803_in_dense#19884, #G_H#19774, #G_L#19771, #active#19803, #bucket#19786, #changed#19817, #delta#19766, #hi#19789, #lo#19788, #start#19767, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{false, Bool}(false)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Scalar{Inf, Float64}(Inf)
        v17 = Finch.Scalar{false, Bool}(false)
        v18 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_1eca22c22f304399a43d33fe3db5c7da_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v17 .= false
        for v34 = 1:v18
            for v35 = 1:v19
                let v36 = v1[v35,v34]
                    let v37 = v0[v35,v34]
                        if !isequal(v37,Inf)
                            v4[v35,v34] := ifelse(Finch.and((v36 >= v2[]),(v36 < v3[])),v36,Inf)
                        end
                        v17[] |= !isequal(v37,Inf)
                    end
                end
            end
        end
        return v5,v6,v4,v7,v8,v9,v0,v10,v11,v12,v13,v14,v17,v15,v3,v2,v16,v1
    end
end)

function kernel_1eca22c22f304399a43d33fe3db5c7da(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19)
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v16))
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_results = kernel_1eca22c22f304399a43d33fe3db5c7da_scalars(v0, v1, glam_s_v2, glam_s_v3, v4, v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, v11, v12, v13, glam_s_v14, glam_s_v15, glam_s_v16, glam_s_v17, v18, v19)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v17, glam_s_v17)
    return map(x -> x === glam_s_v17 ? v17 : x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 66
# arguments: ##active#19803_in_dense#19884 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#19790_new#19816_alt#19898 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19790_new#19816_in_dense#19901 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#19790_new#19816 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19771_stored#19909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19771_stored#19922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19803_alt#19881 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#19774 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19771 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#19786 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19789 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19767 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19803_in_alt#19897 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19790_new#19816_alt#19898, ###D_reached#19790_new#19816_in_dense#19901, ##D_reached#19790_new#19816, ##G_L#19771_stored#19909, ##G_L#19771_stored#19922, ##active#19803_alt#19881, ##active#19803_in_alt#19897, #G_H#19774, #G_L#19771, #bucket#19786, #delta#19766, #hi#19789, #lo#19788, #start#19767, D
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{Inf, Float64}(Inf)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_539776dbc35343169ad06421611da4c9_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v2,v3,v4,v5,v6,v15,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

function kernel_539776dbc35343169ad06421611da4c9(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v13))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_results = kernel_539776dbc35343169ad06421611da4c9_scalars(glam_s_v0, v1, glam_s_v2, v3, glam_s_v4, glam_s_v5, v6, v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, glam_s_v15)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v15, glam_s_v15)
    return map(x -> x === glam_s_v15 ? v15 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 67
# arguments: ###D_reached#19790_new#19816_in_dense#19901 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#19790_new#19816_alt#19898 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19790_new#19816 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19771_stored#19909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19771_stored#19922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19803_alt#19881 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#19774 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19771 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#19786 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19789 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19767 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19790_new#19816_in_alt#19929 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19790_new#19816_alt#19898, ###D_reached#19790_new#19816_in_alt#19929, ##D_reached#19790_new#19816, ##G_L#19771_stored#19909, ##G_L#19771_stored#19922, ##active#19803_alt#19881, #G_H#19774, #G_L#19771, #bucket#19786, #delta#19766, #hi#19789, #lo#19788, #start#19767, D
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{Inf, Float64}(Inf)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_b464a34587b54ac99f9a26de34f0abc8_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v14,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13
    end
end)

function kernel_b464a34587b54ac99f9a26de34f0abc8(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v12))
    glam_s_v14 = Finch.Scalar{false, Bool}(glam_scalar_value(v14))
    glam_results = kernel_b464a34587b54ac99f9a26de34f0abc8_scalars(glam_s_v0, v1, v2, glam_s_v3, glam_s_v4, v5, v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, glam_s_v14)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v14, glam_s_v14)
    return map(x -> x === glam_s_v14 ? v14 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 68
# arguments: ###D_reached#19790_new#19816_alt#19898 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19771_stored#19909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19771_stored#19922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19803_alt#19881 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#19774 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19771 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#19786 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19789 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19767 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19790_new#19816 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19790_new#19816_nnz_count#19902 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#19790_new#19816_alt#19898, ##D_reached#19790_new#19816, ##G_L#19771_stored#19909, ##G_L#19771_stored#19922, ##active#19803_alt#19881, #G_H#19774, #G_L#19771, #bucket#19786, #delta#19766, #hi#19789, #lo#19788, #start#19767, D, ###D_reached#19790_new#19816_nnz_count#19902
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Scalar{0, Int64}(0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{Inf, Float64}(Inf)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_29da1e4f2d6f4198b0ee422fb108de01_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v12 .= Inf
        v13 .= 0
        for v26 = 1:v14
            for v27 = 1:v15
                let v28 = v0[v27,v26]
                    v12[v27,v26] <<Finch.initwrite(Inf)>>= v28
                    v13[] += !isequal(v28,Inf)
                end
            end
        end
        return v0,v12,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13
    end
end)

function kernel_29da1e4f2d6f4198b0ee422fb108de01(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{0, Int64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v10))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_results = kernel_29da1e4f2d6f4198b0ee422fb108de01_scalars(v0, glam_s_v1, glam_s_v2, v3, v4, v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, v11, v12, glam_s_v13, v14, v15)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 69
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#19788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19789 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#19774 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#19786 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#19767 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#19766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#19790_new#19816_alt#19898 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19790_new#19816 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19771_stored#19909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19771_stored#19922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19803_alt#19881 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_L#19771 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#19768 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#19793 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #remaining#19787 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#19796 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19790_new#19816_alt#19898, ##D_reached#19790_new#19816, ##G_L#19771_stored#19909, ##G_L#19771_stored#19922, ##active#19803_alt#19881, #G_H#19774, #G_L#19771, #bucket#19786, #condition#19796, #delta#19766, #start#19767, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{0, Int64}(0)
        v5 = Finch.Scalar{Inf, Float64}(Inf)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = Finch.Scalar{false, Bool}(false)
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_ddcf97da0801463db70232ad2d3f48ff_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v13 .= Inf
        for v33 = 1:v17
            for v34 = 1:v18
                let v35 = v0[v34,v33]
                    v13[v34,v33] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v35 >= v1[]),(v35 < v2[])),v35,Inf)
                end
            end
        end
        v14 .= Inf
        for v36 = 1:v17
            for v37 = 1:v18
                let v38 = v13[v37,v36]
                    if !isequal(v38,Inf)
                        for v39 = 1:v18
                            let v40 = v3[v39,v37]
                                if !isequal((v38 + v40),Inf)
                                    v14[v39,v36] <<min>>= (v38 + v40)
                                end
                            end
                        end
                    end
                end
            end
        end
        for v41 = 1:v17
            for v42 = 1:v18
                v0[v42,v41] <<min>>= v14[v42,v41]
            end
        end
        v4[] += 1
        v15 .= 0
        for v43 = 1:v17
            for v44 = 1:v18
                let v45 = v0[v44,v43]
                    v15[] += Finch.and((v45 >= (v5[] + (v4[] * v6[]))),!isequal(v45,Inf))
                end
            end
        end
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= (v15[] > 0)
        return v7,v8,v9,v10,v11,v3,v12,v4,v16,v6,v5,v0
    end
end)

function kernel_ddcf97da0801463db70232ad2d3f48ff(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_results = kernel_ddcf97da0801463db70232ad2d3f48ff_scalars(v0, glam_s_v1, glam_s_v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, v8, glam_s_v9, glam_s_v10, v11, v12, v13, v14, glam_s_v15, glam_s_v16, v17, v18)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    return map(x -> x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 70
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#19807 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19806 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19807_nnz_count#19934 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_prev#19806, #active#19807, D, D_new, G, ##active#19807_nnz_count#19934
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Scalar{0, Int64}(0)
        v6 = 1
        v7 = 1
    Finch.@finch_kernel function kernel_3a66678059454d34a2379a2864952fdc_scalars(v0,v1,v2,v3,v4,v5,v6,v7)
        v3 .= Inf
        v5 .= 0
        v4 .= Inf
        for v16 = 1:v6
            for v17 = 1:v7
                let v18 = v0[v17,v16]
                    v3[v17,v16] <<Finch.initwrite(Inf)>>= v18
                    v5[] += !isequal(v18,Inf)
                    v4[v17,v16] <<Finch.initwrite(Inf)>>= v18
                end
            end
        end
        return v4,v3,v0,v1,v2,v5
    end
end)

function kernel_3a66678059454d34a2379a2864952fdc(v0, v1, v2, v3, v4, v5, v6, v7)
    glam_s_v5 = Finch.Scalar{0, Int64}(glam_scalar_value(v5))
    glam_results = kernel_3a66678059454d34a2379a2864952fdc_scalars(v0, v1, v2, v3, v4, glam_s_v5, v6, v7)
    glam_scalar_store!(v5, glam_s_v5)
    return map(x -> x === glam_s_v5 ? v5 : x, glam_results)
end

# block kernel 71
# arguments: #D_new_new#19824 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19806 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#19807 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#19825 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_new_new#19824, #D_prev#19806, #active#19807, #changed#19825, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_4cc451fe6f3f494ca10cf9e053b79206_scalars(v0,v1,v2,v3,v4,v5)
        v5[] := true
        return v0,v1,v2,v5,v3,v4
    end
end)

function kernel_4cc451fe6f3f494ca10cf9e053b79206(v0, v1, v2, v3, v4, v5)
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_results = kernel_4cc451fe6f3f494ca10cf9e053b79206_scalars(v0, v1, v2, v3, v4, glam_s_v5)
    glam_scalar_store!(v5, glam_s_v5)
    return map(x -> x === glam_s_v5 ? v5 : x, glam_results)
end

# block kernel 72
# arguments: ##active#19807_alt#19930 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#19824 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19806 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#19807 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #changed#19825 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#19807_in_dense#19933 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#19807_alt#19930, ##active#19807_in_dense#19933, #D_new_new#19824, #D_prev#19806, #active#19807, #changed#19825, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_934580076ea34fd798cb8868116d7159_scalars(v0,v1,v2,v3,v4,v5,v6,v7)
        v7[] := true
        return v0,v7,v1,v2,v3,v4,v5,v6
    end
end)

function kernel_934580076ea34fd798cb8868116d7159(v0, v1, v2, v3, v4, v5, v6, v7)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_results = kernel_934580076ea34fd798cb8868116d7159_scalars(v0, v1, v2, v3, glam_s_v4, v5, v6, glam_s_v7)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 73
# arguments: ##D_new_new#19824_alt#19949 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#19807_alt#19930 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#19807_in_dense#19933 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#19824 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19806 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#19807 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #changed#19825 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19824_in_dense#19952 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#19824_alt#19949, ##D_new_new#19824_in_dense#19952, ##active#19807_alt#19930, ##active#19807_in_dense#19933, #D_new_new#19824, #D_prev#19806, #active#19807, #changed#19825, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_338594ad93104123a9dc1de7d5d67085_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v9[] := true
        return v0,v9,v1,v2,v3,v4,v5,v6,v7,v8
    end
end)

function kernel_338594ad93104123a9dc1de7d5d67085(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_results = kernel_338594ad93104123a9dc1de7d5d67085_scalars(v0, v1, glam_s_v2, v3, v4, v5, glam_s_v6, v7, v8, glam_s_v9)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v6 ? v6 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 74
# arguments: ##active#19807_stored#19957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19807_stored#19958 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#19959 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#19960 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#19824_size#19955 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#19824_size#19956 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#19824_alt#19949 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#19807_alt#19930 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#19824 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19806 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19973 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19807 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19824_est#19961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#19824_use_dense#19954 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#19824_alt#19949, ##D_new_new#19824_use_dense#19954, ##active#19807_alt#19930, #D_new_new#19824, #D_prev#19806, #G_stored#19960, #G_stored#19973, #active#19807, D, G
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0, Int64}(0)
        v5 = Finch.Scalar{0, Int64}(0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_2af7e121b1fb4d6383f29509ce0d17a3_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14[] := min(((max(v0[],1) * max(min(v1[],v2[]),1)) * max(v3[],1)),(v4[] * v5[]))
        v15[] := (v14[] > (0.04 * (v4[] * v5[])))
        return v6,v15,v7,v8,v9,v3,v10,v11,v12,v13
    end
end)

function kernel_2af7e121b1fb4d6383f29509ce0d17a3(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0, Int64}(glam_scalar_value(v5))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_results = kernel_2af7e121b1fb4d6383f29509ce0d17a3_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, v8, v9, glam_s_v10, v11, v12, v13, glam_s_v14, glam_s_v15)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    return map(x -> x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v10 ? v10 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 75
# arguments: #active#19807 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19824_alt#19949 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#19807_alt#19930 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19806 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19960 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19973 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#19824 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19824_nnz_count#19953 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_new_new#19824_alt#19949, ##active#19807_alt#19930, #D_new_new#19824, #D_prev#19806, #G_stored#19960, #G_stored#19973, #active#19807, D, G, ##D_new_new#19824_nnz_count#19953
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = 1
        v11 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_af9ef4670a0248cda49fc671f8d9b937_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13)
        v8 .= Inf
        for v24 = 1:v10
            for v25 = 1:v11
                let v26 = v0[v25,v24]
                    if !isequal(v26,Inf)
                        for v27 = 1:v13
                            v8[v27,v24] <<min>>= (v26 + v1[v27,v25])
                        end
                    end
                end
            end
        end
        v9 .= 0
        for v28 = 1:v10
            for v29 = 1:v13
                v9[] += !isequal(v8[v29,v28],Inf)
            end
        end
        return v2,v3,v8,v4,v5,v6,v0,v7,v1,v9
    end
end)

function kernel_af9ef4670a0248cda49fc671f8d9b937(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v13)
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_results = kernel_af9ef4670a0248cda49fc671f8d9b937_scalars(v0, v1, v2, v3, v4, glam_s_v5, glam_s_v6, v7, v8, glam_s_v9, v10, v11, v13)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x, glam_results)
end

# block kernel 76
# arguments: ##D_new_new#19824_stored#19962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#19824_stored#19963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#19824_size#19964 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#19824_size#19965 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#19824_alt#19949 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#19807_alt#19930 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#19824 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19806 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19960 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19973 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19807 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19824_use_dense#19954 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#19824_to_sparse#19966 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#19824_alt#19949, ##D_new_new#19824_to_sparse#19966, ##D_new_new#19824_use_dense#19954, ##active#19807_alt#19930, #D_new_new#19824, #D_prev#19806, #G_stored#19960, #G_stored#19973, #active#19807, D, G
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Scalar{0, Int64}(0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Scalar{false, Bool}(false)
        v14 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_8c1b616f97e443f1b2da30c56296a93b_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v13[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= !(v13[])
        return v4,v14,v13,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

function kernel_8c1b616f97e443f1b2da30c56296a93b(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v13 = Finch.Scalar{false, Bool}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{false, Bool}(glam_scalar_value(v14))
    glam_results = kernel_8c1b616f97e443f1b2da30c56296a93b_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, v5, v6, v7, glam_s_v8, glam_s_v9, v10, v11, v12, glam_s_v13, glam_s_v14)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    return map(x -> x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 77
# arguments: #D_new_new#19824 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19824_use_dense#19954 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19807_alt#19930 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19806 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19960 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19973 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19807 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19824_alt#19949 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#19824_alt#19949, ##D_new_new#19824_use_dense#19954, ##active#19807_alt#19930, #D_new_new#19824, #D_prev#19806, #G_stored#19960, #G_stored#19973, #active#19807, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Scalar{false, Bool}(false)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = 1
        v11 = 1
    Finch.@finch_kernel function kernel_b3b632e56d6b410fa4e6816d0c967a9f_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v9 .= Inf
        for v24 = 1:v10
            for v25 = 1:v11
                let v26 = v0[v25,v24]
                    if !isequal(v26,Inf)
                        v9[v25,v24] <<Finch.initwrite(Inf)>>= v26
                    end
                end
            end
        end
        return v9,v1,v2,v0,v3,v4,v5,v6,v7,v8
    end
end)

function kernel_b3b632e56d6b410fa4e6816d0c967a9f(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_results = kernel_b3b632e56d6b410fa4e6816d0c967a9f_scalars(v0, glam_s_v1, v2, v3, glam_s_v4, glam_s_v5, v6, v7, v8, v9, v10, v11)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    return map(x -> x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 78
# arguments: #active#19807 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19824_use_dense#19954 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19807_alt#19930 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#19824 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19806 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19960 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19973 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19824_alt#19949 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#19824_alt#19949, ##D_new_new#19824_use_dense#19954, ##active#19807_alt#19930, #D_new_new#19824, #D_prev#19806, #G_stored#19960, #G_stored#19973, #active#19807, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = 1
        v11 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_9d3066542c914957a1cc3d5149ed00bf_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13)
        v9 .= Inf
        for v24 = 1:v10
            for v25 = 1:v11
                let v26 = v0[v25,v24]
                    if !isequal(v26,Inf)
                        for v27 = 1:v13
                            let v28 = v1[v27,v25]
                                if !isequal((v26 + v28),Inf)
                                    v9[v27,v24] <<min>>= (v26 + v28)
                                end
                            end
                        end
                    end
                end
            end
        end
        return v9,v2,v3,v4,v5,v6,v7,v0,v8,v1
    end
end)

function kernel_9d3066542c914957a1cc3d5149ed00bf(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v13)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_results = kernel_9d3066542c914957a1cc3d5149ed00bf_scalars(v0, v1, glam_s_v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, v11, v13)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 79
# arguments: ##D_new_new#19824_use_dense#19954 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#19824_alt#19949 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#19807_alt#19930 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#19824 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19806 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19960 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19973 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19807 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19824_in_dense#19952 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#19824_alt#19949, ##D_new_new#19824_in_dense#19952, ##active#19807_alt#19930, #D_new_new#19824, #D_prev#19806, #G_stored#19960, #G_stored#19973, #active#19807, D, G
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_976d190c751a4ed98b36efb3cd16ebc3_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10 .= false
        v10[] <<Finch.initwrite(false)>>= v0[]
        return v1,v10,v2,v3,v4,v5,v6,v7,v8,v9
    end
end)

function kernel_976d190c751a4ed98b36efb3cd16ebc3(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_results = kernel_976d190c751a4ed98b36efb3cd16ebc3_scalars(glam_s_v0, v1, v2, v3, v4, glam_s_v5, glam_s_v6, v7, v8, v9, glam_s_v10)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 80
# arguments: ###active#19807_alt#19930_size#19970 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#19807_alt#19930_stored#19971 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#19972 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#19973 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#19824_size#19968 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#19824_size#19969 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#19824_alt#19949 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#19807_alt#19930 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#19824 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19806 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19960 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19807 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19824_est#19974 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#19824_use_dense#19967 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#19824_alt#19949, ##D_new_new#19824_use_dense#19967, ##active#19807_alt#19930, #D_new_new#19824, #D_prev#19806, #G_stored#19960, #G_stored#19973, #active#19807, D, G
eval(let
        v0 = Finch.Scalar{0, Int64}(0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0, Int64}(0)
        v5 = Finch.Scalar{0, Int64}(0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_65d91ff56d5b4b899fdb84459750165e_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14[] := min(((max(v0[],1) * max(min(v1[],v2[]),1)) * max(v3[],1)),(v4[] * v5[]))
        v15[] := (v14[] > (0.04 * (v4[] * v5[])))
        return v6,v15,v7,v8,v9,v10,v3,v11,v12,v13
    end
end)

function kernel_65d91ff56d5b4b899fdb84459750165e(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v0 = Finch.Scalar{0, Int64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0, Int64}(glam_scalar_value(v5))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_results = kernel_65d91ff56d5b4b899fdb84459750165e_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, v8, v9, glam_s_v10, v11, v12, v13, glam_s_v14, glam_s_v15)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    return map(x -> x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v10 ? v10 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 81
# arguments: ##active#19807_alt#19930 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19824_alt#19949 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19806 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19960 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19973 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19807 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#19824 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19824_nnz_count#19953 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_new_new#19824_alt#19949, ##active#19807_alt#19930, #D_new_new#19824, #D_prev#19806, #G_stored#19960, #G_stored#19973, #active#19807, D, G, ##D_new_new#19824_nnz_count#19953
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = 1
        v11 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_6e576d9df9ba4ee79c3f3de5be163edf_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13)
        v8 .= Inf
        for v24 = 1:v10
            for v25 = 1:v11
                let v26 = v0[v25,v24]
                    if !isequal(v26,Inf)
                        for v27 = 1:v13
                            v8[v27,v24] <<min>>= (v26 + v1[v27,v25])
                        end
                    end
                end
            end
        end
        v9 .= 0
        for v28 = 1:v10
            for v29 = 1:v13
                v9[] += !isequal(v8[v29,v28],Inf)
            end
        end
        return v2,v0,v8,v3,v4,v5,v6,v7,v1,v9
    end
end)

function kernel_6e576d9df9ba4ee79c3f3de5be163edf(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v13)
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_results = kernel_6e576d9df9ba4ee79c3f3de5be163edf_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, v7, v8, glam_s_v9, v10, v11, v13)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 82
# arguments: ##D_new_new#19824_stored#19975 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#19824_stored#19976 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#19824_size#19977 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#19824_size#19978 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#19824_alt#19949 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#19807_alt#19930 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#19824 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19806 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19960 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19973 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19807 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19824_use_dense#19967 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#19824_to_sparse#19979 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#19824_alt#19949, ##D_new_new#19824_to_sparse#19979, ##D_new_new#19824_use_dense#19967, ##active#19807_alt#19930, #D_new_new#19824, #D_prev#19806, #G_stored#19960, #G_stored#19973, #active#19807, D, G
# reuses kernel_8c1b616f97e443f1b2da30c56296a93b

# block kernel 83
# arguments: #D_new_new#19824 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19824_use_dense#19967 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19807_alt#19930 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19806 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19960 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19973 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19807 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19824_alt#19949 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#19824_alt#19949, ##D_new_new#19824_use_dense#19967, ##active#19807_alt#19930, #D_new_new#19824, #D_prev#19806, #G_stored#19960, #G_stored#19973, #active#19807, D, G
# reuses kernel_b3b632e56d6b410fa4e6816d0c967a9f

# block kernel 84
# arguments: ##active#19807_alt#19930 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19824_use_dense#19967 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#19824 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19806 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19960 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19973 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19807 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19824_alt#19949 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#19824_alt#19949, ##D_new_new#19824_use_dense#19967, ##active#19807_alt#19930, #D_new_new#19824, #D_prev#19806, #G_stored#19960, #G_stored#19973, #active#19807, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = 1
        v11 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_2c8cce1590024ea2bf820a9f68d8a303_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13)
        v9 .= Inf
        for v24 = 1:v10
            for v25 = 1:v11
                let v26 = v0[v25,v24]
                    if !isequal(v26,Inf)
                        for v27 = 1:v13
                            let v28 = v1[v27,v25]
                                if !isequal((v26 + v28),Inf)
                                    v9[v27,v24] <<min>>= (v26 + v28)
                                end
                            end
                        end
                    end
                end
            end
        end
        return v9,v2,v0,v3,v4,v5,v6,v7,v8,v1
    end
end)

function kernel_2c8cce1590024ea2bf820a9f68d8a303(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v13)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_results = kernel_2c8cce1590024ea2bf820a9f68d8a303_scalars(v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, v7, v8, v9, v10, v11, v13)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    return map(x -> x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 85
# arguments: ##D_new_new#19824_use_dense#19967 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#19824_alt#19949 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#19807_alt#19930 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#19824 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19806 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19960 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19973 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19807 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19824_in_dense#19952 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#19824_alt#19949, ##D_new_new#19824_in_dense#19952, ##active#19807_alt#19930, #D_new_new#19824, #D_prev#19806, #G_stored#19960, #G_stored#19973, #active#19807, D, G
# reuses kernel_976d190c751a4ed98b36efb3cd16ebc3

# block kernel 86
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#19824 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19824_alt#19949 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19824_in_dense#19952 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19807_alt#19930 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19806 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19960 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19973 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19807 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#19824_alt#19949, ##D_new_new#19824_in_dense#19952, ##active#19807_alt#19930, #D_new_new#19824, #D_prev#19806, #G_stored#19960, #G_stored#19973, #active#19807, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = 1
        v11 = 1
    Finch.@finch_kernel function kernel_5633ef7f137949159278ec41d336637f_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        for v24 = 1:v10
            for v25 = 1:v11
                v0[v25,v24] <<min>>= v1[v25,v24]
            end
        end
        return v2,v3,v4,v1,v5,v6,v7,v8,v0,v9
    end
end)

function kernel_5633ef7f137949159278ec41d336637f(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_results = kernel_5633ef7f137949159278ec41d336637f_scalars(v0, v1, v2, glam_s_v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, v11)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 87
# arguments: #D_stored#19938 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_stored#19939 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#19824_stored#19940 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#19824_stored#19941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19807_size#19936 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#19807_size#19937 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#19824_alt#19949 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19824_in_dense#19952 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19807_alt#19930 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#19824 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19806 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19960 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19973 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19807 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#19807_est#19942 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19807_use_dense#19935 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#19824_alt#19949, ##D_new_new#19824_in_dense#19952, ##active#19807_alt#19930, ##active#19807_use_dense#19935, #D_new_new#19824, #D_prev#19806, #G_stored#19960, #G_stored#19973, #active#19807, D, G
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0, Int64}(0)
        v5 = Finch.Scalar{0, Int64}(0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Scalar{false, Bool}(false)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Scalar{0.0, Float64}(0.0)
        v17 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_43c6079ad9034223bd060956dd4981b8_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16[] := min(min((v0[] * v1[]),(v2[] * v3[])),(v4[] * v5[]))
        v17[] := (v16[] > (0.04 * (v4[] * v5[])))
        return v6,v7,v8,v17,v9,v10,v11,v12,v13,v14,v15
    end
end)

function kernel_43c6079ad9034223bd060956dd4981b8(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0, Int64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v16 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v16))
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_results = kernel_43c6079ad9034223bd060956dd4981b8_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, v8, v9, v10, glam_s_v11, glam_s_v12, v13, v14, v15, glam_s_v16, glam_s_v17)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v17, glam_s_v17)
    return map(x -> x === glam_s_v17 ? v17 : x === glam_s_v16 ? v16 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 88
# arguments: #D_new_new#19824 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19806 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19824_alt#19949 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19824_in_dense#19952 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19807_alt#19930 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19960 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19973 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#19807 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19807_nnz_count#19934 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_new_new#19824_alt#19949, ##D_new_new#19824_in_dense#19952, ##active#19807_alt#19930, #D_new_new#19824, #D_prev#19806, #G_stored#19960, #G_stored#19973, #active#19807, D, G, ##active#19807_nnz_count#19934
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_5f7b60d7d14a41878447292fc016a4e3_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v9 .= Inf
        v10 .= 0
        for v25 = 1:v11
            for v26 = 1:v12
                let v27 = v2[v26,v25]
                    let v28 = v1[v26,v25]
                        let v29 = v0[v26,v25]
                            v9[v26,v25] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v29,Inf),!isequal(v28,v27)),v27,Inf)
                            v10[] += !isequal(ifelse(Finch.and(!isequal(v29,Inf),!isequal(v28,v27)),v27,Inf),Inf)
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v0,v1,v6,v7,v9,v2,v8,v10
    end
end)

function kernel_5f7b60d7d14a41878447292fc016a4e3(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_results = kernel_5f7b60d7d14a41878447292fc016a4e3_scalars(v0, v1, v2, v3, glam_s_v4, v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10, v11, v12)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 89
# arguments: ##active#19807_stored#19943 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19807_stored#19944 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19807_size#19945 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#19807_size#19946 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#19824_alt#19949 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19824_in_dense#19952 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19807_alt#19930 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#19824 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19806 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19960 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19973 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19807 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#19807_use_dense#19935 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19807_to_sparse#19947 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#19824_alt#19949, ##D_new_new#19824_in_dense#19952, ##active#19807_alt#19930, ##active#19807_to_sparse#19947, ##active#19807_use_dense#19935, #D_new_new#19824, #D_prev#19806, #G_stored#19960, #G_stored#19973, #active#19807, D, G
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Scalar{0, Int64}(0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Scalar{false, Bool}(false)
        v15 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_102a896724064efd9f6f8db8e232643e_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= !(v14[])
        return v4,v5,v6,v15,v14,v7,v8,v9,v10,v11,v12,v13
    end
end)

function kernel_102a896724064efd9f6f8db8e232643e(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v14 = Finch.Scalar{false, Bool}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_results = kernel_102a896724064efd9f6f8db8e232643e_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, glam_s_v5, v6, v7, v8, glam_s_v9, glam_s_v10, v11, v12, v13, glam_s_v14, glam_s_v15)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    return map(x -> x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 90
# arguments: #active#19807 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19824_alt#19949 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19824_in_dense#19952 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19807_use_dense#19935 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#19824 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19806 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19960 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19973 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#19807_alt#19930 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#19824_alt#19949, ##D_new_new#19824_in_dense#19952, ##active#19807_alt#19930, ##active#19807_use_dense#19935, #D_new_new#19824, #D_prev#19806, #G_stored#19960, #G_stored#19973, #active#19807, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_565a99494d6d4381b57afd37829569e9_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v10 .= Inf
        for v25 = 1:v11
            for v26 = 1:v12
                let v27 = v0[v26,v25]
                    if !isequal(v27,Inf)
                        v10[v26,v25] <<Finch.initwrite(Inf)>>= v27
                    end
                end
            end
        end
        return v1,v2,v10,v3,v4,v5,v6,v7,v0,v8,v9
    end
end)

function kernel_565a99494d6d4381b57afd37829569e9(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_results = kernel_565a99494d6d4381b57afd37829569e9_scalars(v0, v1, glam_s_v2, glam_s_v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, v11, v12)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 91
# arguments: #D_new_new#19824 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19806 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19824_alt#19949 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19824_in_dense#19952 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19807_use_dense#19935 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#19960 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19973 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19807 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#19807_alt#19930 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#19824_alt#19949, ##D_new_new#19824_in_dense#19952, ##active#19807_alt#19930, ##active#19807_use_dense#19935, #D_new_new#19824, #D_prev#19806, #G_stored#19960, #G_stored#19973, #active#19807, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_40a27836417547bd96083810aca1aa85_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v10 .= Inf
        for v25 = 1:v11
            for v26 = 1:v12
                let v27 = v2[v26,v25]
                    let v28 = v1[v26,v25]
                        let v29 = v0[v26,v25]
                            if !isequal(ifelse(Finch.and(!isequal(v29,Inf),!isequal(v28,v27)),v27,Inf),Inf)
                                v10[v26,v25] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v29,Inf),!isequal(v28,v27)),v27,Inf)
                            end
                        end
                    end
                end
            end
        end
        return v3,v4,v10,v5,v0,v1,v6,v7,v8,v2,v9
    end
end)

function kernel_40a27836417547bd96083810aca1aa85(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_results = kernel_40a27836417547bd96083810aca1aa85_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, v10, v11, v12)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 92
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19824_alt#19949 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19824_in_dense#19952 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19807_alt#19930 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#19824 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19806 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19960 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19973 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19807 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#19824_alt#19949, ##D_new_new#19824_in_dense#19952, ##active#19807_alt#19930, #D_new_new#19824, #D_prev#19806, #G_stored#19960, #G_stored#19973, #active#19807, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = 1
        v11 = 1
    Finch.@finch_kernel function kernel_94334d8ebcf64863aecad52f96133789_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        for v24 = 1:v10
            for v25 = 1:v11
                v0[v25,v24] <<min>>= v1[v25,v24]
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v0,v9
    end
end)

function kernel_94334d8ebcf64863aecad52f96133789(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_results = kernel_94334d8ebcf64863aecad52f96133789_scalars(v0, v1, glam_s_v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, v11)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 93
# arguments: #D_stored#19938 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_stored#19939 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#19824_stored#19940 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#19824_stored#19941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19807_size#19936 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#19807_size#19937 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#19824_alt#19949 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19824_in_dense#19952 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19807_alt#19930 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#19824 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19806 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19960 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19973 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19807 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#19807_est#19942 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19807_use_dense#19935 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#19824_alt#19949, ##D_new_new#19824_in_dense#19952, ##active#19807_alt#19930, ##active#19807_use_dense#19935, #D_new_new#19824, #D_prev#19806, #G_stored#19960, #G_stored#19973, #active#19807, D, G
# reuses kernel_43c6079ad9034223bd060956dd4981b8

# block kernel 94
# arguments: ##D_new_new#19824_alt#19949 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19806 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19824_in_dense#19952 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19807_alt#19930 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#19824 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19960 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19973 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#19807 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19807_nnz_count#19934 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_new_new#19824_alt#19949, ##D_new_new#19824_in_dense#19952, ##active#19807_alt#19930, #D_new_new#19824, #D_prev#19806, #G_stored#19960, #G_stored#19973, #active#19807, D, G, ##active#19807_nnz_count#19934
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_322a612b35cb41bb930302f589036157_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v9 .= Inf
        v10 .= 0
        for v25 = 1:v11
            for v26 = 1:v12
                let v27 = v2[v26,v25]
                    let v28 = v1[v26,v25]
                        let v29 = v0[v26,v25]
                            v9[v26,v25] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v29,Inf),!isequal(v28,v27)),v27,Inf)
                            v10[] += !isequal(ifelse(Finch.and(!isequal(v29,Inf),!isequal(v28,v27)),v27,Inf),Inf)
                        end
                    end
                end
            end
        end
        return v0,v3,v4,v5,v1,v6,v7,v9,v2,v8,v10
    end
end)

function kernel_322a612b35cb41bb930302f589036157(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_results = kernel_322a612b35cb41bb930302f589036157_scalars(v0, v1, v2, glam_s_v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10, v11, v12)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 95
# arguments: ##active#19807_stored#19943 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19807_stored#19944 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19807_size#19945 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#19807_size#19946 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#19824_alt#19949 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19824_in_dense#19952 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19807_alt#19930 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#19824 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19806 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19960 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19973 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19807 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#19807_use_dense#19935 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19807_to_sparse#19947 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#19824_alt#19949, ##D_new_new#19824_in_dense#19952, ##active#19807_alt#19930, ##active#19807_to_sparse#19947, ##active#19807_use_dense#19935, #D_new_new#19824, #D_prev#19806, #G_stored#19960, #G_stored#19973, #active#19807, D, G
# reuses kernel_102a896724064efd9f6f8db8e232643e

# block kernel 96
# arguments: #active#19807 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19824_alt#19949 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19824_in_dense#19952 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19807_use_dense#19935 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#19824 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19806 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19960 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19973 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#19807_alt#19930 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#19824_alt#19949, ##D_new_new#19824_in_dense#19952, ##active#19807_alt#19930, ##active#19807_use_dense#19935, #D_new_new#19824, #D_prev#19806, #G_stored#19960, #G_stored#19973, #active#19807, D, G
# reuses kernel_565a99494d6d4381b57afd37829569e9

# block kernel 97
# arguments: ##D_new_new#19824_alt#19949 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19806 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19824_in_dense#19952 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19807_use_dense#19935 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#19824 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19960 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19973 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19807 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#19807_alt#19930 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#19824_alt#19949, ##D_new_new#19824_in_dense#19952, ##active#19807_alt#19930, ##active#19807_use_dense#19935, #D_new_new#19824, #D_prev#19806, #G_stored#19960, #G_stored#19973, #active#19807, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_820d06f7ff7e4ab0ba9ba446e47f5ed5_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v10 .= Inf
        for v25 = 1:v11
            for v26 = 1:v12
                let v27 = v2[v26,v25]
                    let v28 = v1[v26,v25]
                        let v29 = v0[v26,v25]
                            if !isequal(ifelse(Finch.and(!isequal(v29,Inf),!isequal(v28,v27)),v27,Inf),Inf)
                                v10[v26,v25] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v29,Inf),!isequal(v28,v27)),v27,Inf)
                            end
                        end
                    end
                end
            end
        end
        return v0,v3,v10,v4,v5,v1,v6,v7,v8,v2,v9
    end
end)

function kernel_820d06f7ff7e4ab0ba9ba446e47f5ed5(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_results = kernel_820d06f7ff7e4ab0ba9ba446e47f5ed5_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, v11, v12)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 98
# arguments: ##active#19807_use_dense#19935 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#19824_alt#19949 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19824_in_dense#19952 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19807_alt#19930 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#19824 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19806 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19960 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19973 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19807 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#19807_in_dense#19933 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#19824_alt#19949, ##D_new_new#19824_in_dense#19952, ##active#19807_alt#19930, ##active#19807_in_dense#19933, ##active#19807_use_dense#19935, #D_new_new#19824, #D_prev#19806, #G_stored#19960, #G_stored#19973, #active#19807, D, G
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_59d828fe0c5f405fa758eb6f8c4e4c36_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v11,v0,v4,v5,v6,v7,v8,v9,v10
    end
end)

function kernel_59d828fe0c5f405fa758eb6f8c4e4c36(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_results = kernel_59d828fe0c5f405fa758eb6f8c4e4c36_scalars(glam_s_v0, v1, glam_s_v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, glam_s_v11)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 99
# arguments: #active#19807 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19806 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19824_alt#19949 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19824_in_dense#19952 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19807_alt#19930 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#19807_in_dense#19933 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#19824 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19960 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19973 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#19825 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#19824_alt#19949, ##D_new_new#19824_in_dense#19952, ##active#19807_alt#19930, ##active#19807_in_dense#19933, #D_new_new#19824, #D_prev#19806, #G_stored#19960, #G_stored#19973, #active#19807, #changed#19825, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Scalar{false, Bool}(false)
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_eca74768c28641e1844ba5f11a1edbd7_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v11 .= false
        for v26 = 1:v12
            for v27 = 1:v13
                let v28 = v0[v27,v26]
                    if !isequal(v28,Inf)
                        v2[v27,v26] := v1[v27,v26]
                    end
                    v11[] |= !isequal(v28,Inf)
                end
            end
        end
        return v3,v4,v5,v6,v7,v2,v8,v9,v0,v11,v1,v10
    end
end)

function kernel_eca74768c28641e1844ba5f11a1edbd7(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_results = kernel_eca74768c28641e1844ba5f11a1edbd7_scalars(v0, v1, v2, v3, glam_s_v4, v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, v10, glam_s_v11, v12, v13)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 100
# arguments: ##active#19807_alt#19930 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19806 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19824_alt#19949 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19824_in_dense#19952 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19807_in_dense#19933 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#19824 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19960 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19973 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19807 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#19825 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#19824_alt#19949, ##D_new_new#19824_in_dense#19952, ##active#19807_alt#19930, ##active#19807_in_dense#19933, #D_new_new#19824, #D_prev#19806, #G_stored#19960, #G_stored#19973, #active#19807, #changed#19825, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Scalar{false, Bool}(false)
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_d3495c1a1885443aa71e5394191db556_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v11 .= false
        for v26 = 1:v12
            for v27 = 1:v13
                let v28 = v0[v27,v26]
                    if !isequal(v28,Inf)
                        v2[v27,v26] := v1[v27,v26]
                    end
                    v11[] |= !isequal(v28,Inf)
                end
            end
        end
        return v3,v4,v0,v5,v6,v2,v7,v8,v9,v11,v1,v10
    end
end)

function kernel_d3495c1a1885443aa71e5394191db556(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_results = kernel_d3495c1a1885443aa71e5394191db556_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, v9, v10, glam_s_v11, v12, v13)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 101
# arguments: ##active#19807_in_dense#19933 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#19824_in_dense#19952 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19807_in_alt#19948 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#19824_in_dense#19952, ##active#19807_in_alt#19948, D
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Scalar{false, Bool}(false)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_7e46239a40264e1ca839019e875dd0ea_scalars(v0,v1,v2,v3)
        v3 .= false
        v3[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v3,v2
    end
end)

function kernel_7e46239a40264e1ca839019e875dd0ea(v0, v1, v2, v3)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_results = kernel_7e46239a40264e1ca839019e875dd0ea_scalars(glam_s_v0, glam_s_v1, v2, glam_s_v3)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    return map(x -> x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 102
# arguments: ##D_new_new#19824_in_dense#19952 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19824_in_alt#19980 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#19824_in_alt#19980, D
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_ef7ffea66da240839f416ab293975134_scalars(v0,v1,v2)
        v2 .= false
        v2[] <<Finch.initwrite(false)>>= !(v0[])
        return v2,v1
    end
end)

function kernel_ef7ffea66da240839f416ab293975134(v0, v1, v2)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_results = kernel_ef7ffea66da240839f416ab293975134_scalars(glam_s_v0, v1, glam_s_v2)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    return map(x -> x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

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
    local nS0, nG0, D_new, D, _ok_19798, _condition_19799, _delta_19766, _start_19767, _init_arg_19769, _init_arg_19770, _D_bucket_19768, _ok_19777, _condition_19797, _D_reached_19782, _bucket_19778, _remaining_19779, _condition_19785, _init_arg_19810, _init_arg_19811, _active_19801, __active_19801_nnz_count_19836, _init_arg_19814, _init_arg_19815, __D_reached_19782_new_19808, ___D_reached_19782_new_19808_nnz_count_19853, _init_arg_19833, _init_arg_19834, __active_19801_alt_19832, _init_arg_19850, _init_arg_19851, ___D_reached_19782_new_19808_alt_19849, _G_stored_19860, _G_stored_19873, _lo_19780, _hi_19781, __D_bucket_19768_prev_19800, _changed_19809, __active_19801_in_dense_19835, ___D_reached_19782_new_19808_in_dense_19852, ___D_reached_19782_new_19808_size_19855, ___D_reached_19782_new_19808_size_19856, __active_19801_stored_19857, __active_19801_stored_19858, _G_size_19859, ___D_reached_19782_new_19808_est_19861, ___D_reached_19782_new_19808_use_dense_19854, ___D_reached_19782_new_19808_stored_19862, ___D_reached_19782_new_19808_stored_19863, ___D_reached_19782_new_19808_size_19864, ___D_reached_19782_new_19808_size_19865, ___D_reached_19782_new_19808_to_sparse_19866, ___D_reached_19782_new_19808_size_19868, ___D_reached_19782_new_19808_size_19869, ___active_19801_alt_19832_size_19870, ___active_19801_alt_19832_stored_19871, _G_size_19872, ___D_reached_19782_new_19808_est_19874, ___D_reached_19782_new_19808_use_dense_19867, ___D_reached_19782_new_19808_stored_19875, ___D_reached_19782_new_19808_stored_19876, ___D_reached_19782_new_19808_size_19877, ___D_reached_19782_new_19808_size_19878, ___D_reached_19782_new_19808_to_sparse_19879, __active_19801_size_19838, __active_19801_size_19839, ___D_reached_19782_new_19808_stored_19840, ___D_reached_19782_new_19808_stored_19841, __active_19801_est_19842, __active_19801_use_dense_19837, __active_19801_stored_19843, __active_19801_stored_19844, __active_19801_size_19845, __active_19801_size_19846, __active_19801_to_sparse_19847, __active_19801_in_alt_19848, ___D_reached_19782_new_19808_in_alt_19880, _G_L_19771, _G_H_19774, _D_reached_19790, _bucket_19786, _remaining_19787, _condition_19796, _init_arg_19818, _init_arg_19819, _active_19803, __active_19803_nnz_count_19885, _init_arg_19822, _init_arg_19823, __D_reached_19790_new_19816, ___D_reached_19790_new_19816_nnz_count_19902, _init_arg_19882, _init_arg_19883, __active_19803_alt_19881, _init_arg_19899, _init_arg_19900, ___D_reached_19790_new_19816_alt_19898, __G_L_19771_stored_19909, __G_L_19771_stored_19922, _lo_19788, _hi_19789, __D_bucket_19768_prev_19802, _changed_19817, __active_19803_in_dense_19884, ___D_reached_19790_new_19816_in_dense_19901, ___D_reached_19790_new_19816_size_19904, ___D_reached_19790_new_19816_size_19905, __active_19803_stored_19906, __active_19803_stored_19907, __G_L_19771_size_19908, ___D_reached_19790_new_19816_est_19910, ___D_reached_19790_new_19816_use_dense_19903, ___D_reached_19790_new_19816_stored_19911, ___D_reached_19790_new_19816_stored_19912, ___D_reached_19790_new_19816_size_19913, ___D_reached_19790_new_19816_size_19914, ___D_reached_19790_new_19816_to_sparse_19915, ___D_reached_19790_new_19816_size_19917, ___D_reached_19790_new_19816_size_19918, ___active_19803_alt_19881_size_19919, ___active_19803_alt_19881_stored_19920, __G_L_19771_size_19921, ___D_reached_19790_new_19816_est_19923, ___D_reached_19790_new_19816_use_dense_19916, ___D_reached_19790_new_19816_stored_19924, ___D_reached_19790_new_19816_stored_19925, ___D_reached_19790_new_19816_size_19926, ___D_reached_19790_new_19816_size_19927, ___D_reached_19790_new_19816_to_sparse_19928, __active_19803_size_19887, __active_19803_size_19888, ___D_reached_19790_new_19816_stored_19889, ___D_reached_19790_new_19816_stored_19890, __active_19803_est_19891, __active_19803_use_dense_19886, __active_19803_stored_19892, __active_19803_stored_19893, __active_19803_size_19894, __active_19803_size_19895, __active_19803_to_sparse_19896, __active_19803_in_alt_19897, ___D_reached_19790_new_19816_in_alt_19929, _D_reached_heavy_19793, _active_19807, _D_prev_19806, __active_19807_nnz_count_19934, _init_arg_19830, _init_arg_19831, _D_new_new_19824, __D_new_new_19824_nnz_count_19953, _changed_19825, _init_arg_19931, _init_arg_19932, __active_19807_alt_19930, __active_19807_in_dense_19933, _init_arg_19950, _init_arg_19951, __D_new_new_19824_alt_19949, __D_new_new_19824_in_dense_19952, _G_stored_19960, _G_stored_19973, __D_new_new_19824_size_19955, __D_new_new_19824_size_19956, __active_19807_stored_19957, __active_19807_stored_19958, _G_size_19959, __D_new_new_19824_est_19961, __D_new_new_19824_use_dense_19954, __D_new_new_19824_stored_19962, __D_new_new_19824_stored_19963, __D_new_new_19824_size_19964, __D_new_new_19824_size_19965, __D_new_new_19824_to_sparse_19966, __D_new_new_19824_size_19968, __D_new_new_19824_size_19969, ___active_19807_alt_19930_size_19970, ___active_19807_alt_19930_stored_19971, _G_size_19972, __D_new_new_19824_est_19974, __D_new_new_19824_use_dense_19967, __D_new_new_19824_stored_19975, __D_new_new_19824_stored_19976, __D_new_new_19824_size_19977, __D_new_new_19824_size_19978, __D_new_new_19824_to_sparse_19979, __active_19807_size_19936, __active_19807_size_19937, _D_stored_19938, _D_stored_19939, __D_new_new_19824_stored_19940, __D_new_new_19824_stored_19941, __active_19807_est_19942, __active_19807_use_dense_19935, __active_19807_stored_19943, __active_19807_stored_19944, __active_19807_size_19945, __active_19807_size_19946, __active_19807_to_sparse_19947, __active_19807_in_alt_19948, __D_new_new_19824_in_alt_19980
    glam_args = (G, S, )
    nS0 = glam_size(S, 0)
    nG0 = glam_size(G, 0)
    D_new = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(nS0[]) * Int(nG0[]))), Int(nG0[])), Int(nS0[])))
    nG0 = glam_release!(nG0, glam_args)
    nS0 = glam_release!(nS0, glam_args)
    D = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(S, 0), finch_size(S, 1), ))
    _ok_19798 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _condition_19799 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_condition_19799, D, D_new, G, ) = kernel_cfbc4e09074942599233846666ce252c(S, G, D_new, D, _ok_19798, _condition_19799, finch_size(S, 0), finch_size(S, 1), finch_size(G, 0), finch_size(G, 1))
    _ok_19798 = glam_release!(_ok_19798, glam_args)
    if _condition_19799[]
        _condition_19799 = glam_release!(_condition_19799, glam_args)
        _delta_19766 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _start_19767 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
        (_delta_19766, _start_19767, D, G, ) = kernel_87c6618b843b4ce6a680c213d976ca9c(D, G, _delta_19766, _start_19767, finch_size(D, 0), finch_size(D, 1))
        D_new = glam_release!(D_new, glam_args)
        _init_arg_19769 = glam_size(D, 0)
        _init_arg_19770 = glam_size(D, 1)
        _D_bucket_19768 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_19769[]) * Int(_init_arg_19770[]))), Int(_init_arg_19770[])), Int(_init_arg_19769[])))
        _ok_19777 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _condition_19797 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_D_bucket_19768, _condition_19797, _delta_19766, _init_arg_19769, _init_arg_19770, _start_19767, D, G, ) = kernel_2f6b36fcb9584d64885858ad1f886a10(G, _delta_19766, _D_bucket_19768, _init_arg_19769, _init_arg_19770, _start_19767, D, _ok_19777, _condition_19797, finch_size(G, 0), finch_size(G, 1))
        _ok_19777 = glam_release!(_ok_19777, glam_args)
        if _condition_19797[]
            _condition_19797 = glam_release!(_condition_19797, glam_args)
            _D_reached_19782 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_19769[]) * Int(_init_arg_19770[]))), Int(_init_arg_19770[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_19769[]) + 1)), zeros(Bool, Int(_init_arg_19769[]) * Int(_init_arg_19770[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_19769[])))
            _init_arg_19769 = glam_release!(_init_arg_19769, glam_args)
            _init_arg_19770 = glam_release!(_init_arg_19770, glam_args)
            _bucket_19778 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _remaining_19779 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _condition_19785 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_D_bucket_19768, _D_reached_19782, _bucket_19778, _condition_19785, _delta_19766, _start_19767, D, G, ) = kernel_4605eed8d5174698b67b0ac74a5d621b(_D_bucket_19768, _D_reached_19782, _delta_19766, _start_19767, D, G, _bucket_19778, _remaining_19779, _condition_19785)
            _remaining_19779 = glam_release!(_remaining_19779, glam_args)
            _init_arg_19810 = glam_size(_D_bucket_19768, 0)
            _init_arg_19811 = glam_size(_D_bucket_19768, 1)
            _D_bucket_19768 = glam_release!(_D_bucket_19768, glam_args)
            _active_19801 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_19810[]) * Int(_init_arg_19811[]))), Int(_init_arg_19811[])), Int(_init_arg_19810[])))
            _init_arg_19810 = glam_release!(_init_arg_19810, glam_args)
            _init_arg_19811 = glam_release!(_init_arg_19811, glam_args)
            __active_19801_nnz_count_19836 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
            __active_19801_nnz_count_19836 = glam_release!(__active_19801_nnz_count_19836, glam_args)
            _init_arg_19814 = glam_size(_D_reached_19782, 0)
            _init_arg_19815 = glam_size(_D_reached_19782, 1)
            _D_reached_19782 = glam_release!(_D_reached_19782, glam_args)
            __D_reached_19782_new_19808 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_19814[]) * Int(_init_arg_19815[]))), Int(_init_arg_19815[])), Int(_init_arg_19814[])))
            _init_arg_19814 = glam_release!(_init_arg_19814, glam_args)
            _init_arg_19815 = glam_release!(_init_arg_19815, glam_args)
            ___D_reached_19782_new_19808_nnz_count_19853 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
            _init_arg_19833 = glam_size(_active_19801, 0)
            _init_arg_19834 = glam_size(_active_19801, 1)
            _active_19801 = glam_release!(_active_19801, glam_args)
            __active_19801_alt_19832 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_19833[]) * Int(_init_arg_19834[]))), Int(_init_arg_19834[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_19833[]) + 1)), zeros(Bool, Int(_init_arg_19833[]) * Int(_init_arg_19834[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_19833[])))
            _init_arg_19833 = glam_release!(_init_arg_19833, glam_args)
            _init_arg_19834 = glam_release!(_init_arg_19834, glam_args)
            _init_arg_19850 = glam_size(__D_reached_19782_new_19808, 0)
            _init_arg_19851 = glam_size(__D_reached_19782_new_19808, 1)
            ___D_reached_19782_new_19808_alt_19849 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_19850[]) * Int(_init_arg_19851[]))), Int(_init_arg_19851[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_19850[]) + 1)), zeros(Bool, Int(_init_arg_19850[]) * Int(_init_arg_19851[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_19850[])))
            _init_arg_19850 = glam_release!(_init_arg_19850, glam_args)
            _init_arg_19851 = glam_release!(_init_arg_19851, glam_args)
            _G_stored_19860 = glam_dimension_size(G, 1)
            _G_stored_19873 = glam_dimension_size(G, 1)
            while _condition_19785[]
                _condition_19785 = glam_release!(_condition_19785, glam_args)
                _lo_19780 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_19781 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _active_19801 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                __D_bucket_19768_prev_19800 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                _changed_19809 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __active_19801_in_dense_19835 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                ___D_reached_19782_new_19808_in_dense_19852 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __active_19801_nnz_count_19836 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                (___D_reached_19782_new_19808_alt_19849, ___D_reached_19782_new_19808_in_dense_19852, __D_bucket_19768_prev_19800, __D_reached_19782_new_19808, __active_19801_alt_19832, __active_19801_in_dense_19835, _G_stored_19860, _G_stored_19873, _active_19801, _bucket_19778, _changed_19809, _delta_19766, _hi_19781, _lo_19780, _start_19767, D, G, __active_19801_nnz_count_19836, ) = kernel_d9aae1292c40467496a336089decc403(_start_19767, _bucket_19778, _delta_19766, D, ___D_reached_19782_new_19808_alt_19849, __D_reached_19782_new_19808, __active_19801_alt_19832, _G_stored_19860, _G_stored_19873, G, _lo_19780, _hi_19781, _active_19801, __D_bucket_19768_prev_19800, _changed_19809, __active_19801_in_dense_19835, ___D_reached_19782_new_19808_in_dense_19852, __active_19801_nnz_count_19836, finch_size(D, 0), finch_size(D, 1))
                while _changed_19809[]
                    _changed_19809 = glam_release!(_changed_19809, glam_args)
                    ___D_reached_19782_new_19808_in_dense_19852 = glam_release!(___D_reached_19782_new_19808_in_dense_19852, glam_args)
                    if __active_19801_in_dense_19835[]
                        __active_19801_in_dense_19835 = glam_release!(__active_19801_in_dense_19835, glam_args)
                        ___D_reached_19782_new_19808_size_19855 = glam_size(__D_reached_19782_new_19808, 0)
                        ___D_reached_19782_new_19808_size_19856 = glam_size(__D_reached_19782_new_19808, 1)
                        __active_19801_stored_19857 = glam_nnz(_active_19801, __active_19801_nnz_count_19836, 0)
                        __active_19801_stored_19858 = glam_nnz(_active_19801, __active_19801_nnz_count_19836, 1)
                        _G_size_19859 = glam_size(G, 0)
                        ___D_reached_19782_new_19808_est_19861 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        ___D_reached_19782_new_19808_use_dense_19854 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___D_reached_19782_new_19808_alt_19849, ___D_reached_19782_new_19808_use_dense_19854, __D_bucket_19768_prev_19800, __D_reached_19782_new_19808, __active_19801_alt_19832, _G_stored_19860, _G_stored_19873, _active_19801, _bucket_19778, _delta_19766, _hi_19781, _lo_19780, _start_19767, D, G, ) = kernel_5dd15620d0cd4a83ab2bed283d689bf4(__active_19801_stored_19857, __active_19801_stored_19858, _G_size_19859, _G_stored_19860, ___D_reached_19782_new_19808_size_19855, ___D_reached_19782_new_19808_size_19856, ___D_reached_19782_new_19808_alt_19849, __D_bucket_19768_prev_19800, __D_reached_19782_new_19808, __active_19801_alt_19832, _G_stored_19873, _active_19801, _bucket_19778, _delta_19766, _hi_19781, _lo_19780, _start_19767, D, G, ___D_reached_19782_new_19808_est_19861, ___D_reached_19782_new_19808_use_dense_19854)
                        ___D_reached_19782_new_19808_est_19861 = glam_release!(___D_reached_19782_new_19808_est_19861, glam_args)
                        ___D_reached_19782_new_19808_size_19855 = glam_release!(___D_reached_19782_new_19808_size_19855, glam_args)
                        ___D_reached_19782_new_19808_size_19856 = glam_release!(___D_reached_19782_new_19808_size_19856, glam_args)
                        __active_19801_stored_19857 = glam_release!(__active_19801_stored_19857, glam_args)
                        __active_19801_stored_19858 = glam_release!(__active_19801_stored_19858, glam_args)
                        _G_size_19859 = glam_release!(_G_size_19859, glam_args)
                        if ___D_reached_19782_new_19808_use_dense_19854[]
                            ___D_reached_19782_new_19808_nnz_count_19853 = glam_release!(___D_reached_19782_new_19808_nnz_count_19853, glam_args)
                            __D_reached_19782_new_19808 = glam_release!(__D_reached_19782_new_19808, glam_args)
                            __D_reached_19782_new_19808 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_active_19801, 0), finch_size(G, 1), ))
                            ___D_reached_19782_new_19808_nnz_count_19853 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            (___D_reached_19782_new_19808_alt_19849, __D_bucket_19768_prev_19800, __D_reached_19782_new_19808, __active_19801_alt_19832, _G_stored_19860, _G_stored_19873, _active_19801, _bucket_19778, _delta_19766, _hi_19781, _lo_19780, _start_19767, D, G, ___D_reached_19782_new_19808_nnz_count_19853, ) = kernel_e2b9ae96e7eb4366b47362809a3836f6(_active_19801, G, ___D_reached_19782_new_19808_alt_19849, __D_bucket_19768_prev_19800, __active_19801_alt_19832, _G_stored_19860, _G_stored_19873, _bucket_19778, _delta_19766, _hi_19781, _lo_19780, _start_19767, D, __D_reached_19782_new_19808, ___D_reached_19782_new_19808_nnz_count_19853, finch_size(_active_19801, 0), finch_size(_active_19801, 1), finch_size(G, 1))
                            ___D_reached_19782_new_19808_use_dense_19854 = glam_release!(___D_reached_19782_new_19808_use_dense_19854, glam_args)
                            ___D_reached_19782_new_19808_stored_19862 = glam_nnz(__D_reached_19782_new_19808, ___D_reached_19782_new_19808_nnz_count_19853, 0)
                            ___D_reached_19782_new_19808_stored_19863 = glam_nnz(__D_reached_19782_new_19808, ___D_reached_19782_new_19808_nnz_count_19853, 1)
                            ___D_reached_19782_new_19808_size_19864 = glam_size(__D_reached_19782_new_19808, 0)
                            ___D_reached_19782_new_19808_size_19865 = glam_size(__D_reached_19782_new_19808, 1)
                            ___D_reached_19782_new_19808_use_dense_19854 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            ___D_reached_19782_new_19808_to_sparse_19866 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (___D_reached_19782_new_19808_alt_19849, ___D_reached_19782_new_19808_to_sparse_19866, ___D_reached_19782_new_19808_use_dense_19854, __D_bucket_19768_prev_19800, __D_reached_19782_new_19808, __active_19801_alt_19832, _G_stored_19860, _G_stored_19873, _active_19801, _bucket_19778, _delta_19766, _hi_19781, _lo_19780, _start_19767, D, G, ) = kernel_5b8581e894ea4f0d9604e3c59ffdc637(___D_reached_19782_new_19808_stored_19862, ___D_reached_19782_new_19808_stored_19863, ___D_reached_19782_new_19808_size_19864, ___D_reached_19782_new_19808_size_19865, ___D_reached_19782_new_19808_alt_19849, __D_bucket_19768_prev_19800, __D_reached_19782_new_19808, __active_19801_alt_19832, _G_stored_19860, _G_stored_19873, _active_19801, _bucket_19778, _delta_19766, _hi_19781, _lo_19780, _start_19767, D, G, ___D_reached_19782_new_19808_use_dense_19854, ___D_reached_19782_new_19808_to_sparse_19866)
                            ___D_reached_19782_new_19808_size_19864 = glam_release!(___D_reached_19782_new_19808_size_19864, glam_args)
                            ___D_reached_19782_new_19808_size_19865 = glam_release!(___D_reached_19782_new_19808_size_19865, glam_args)
                            ___D_reached_19782_new_19808_stored_19862 = glam_release!(___D_reached_19782_new_19808_stored_19862, glam_args)
                            ___D_reached_19782_new_19808_stored_19863 = glam_release!(___D_reached_19782_new_19808_stored_19863, glam_args)
                            if ___D_reached_19782_new_19808_to_sparse_19866[]
                                ___D_reached_19782_new_19808_to_sparse_19866 = glam_release!(___D_reached_19782_new_19808_to_sparse_19866, glam_args)
                                ___D_reached_19782_new_19808_alt_19849 = glam_release!(___D_reached_19782_new_19808_alt_19849, glam_args)
                                ___D_reached_19782_new_19808_alt_19849 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_reached_19782_new_19808, 0), finch_size(__D_reached_19782_new_19808, 1), ))
                                (___D_reached_19782_new_19808_alt_19849, ___D_reached_19782_new_19808_use_dense_19854, __D_bucket_19768_prev_19800, __D_reached_19782_new_19808, __active_19801_alt_19832, _G_stored_19860, _G_stored_19873, _active_19801, _bucket_19778, _delta_19766, _hi_19781, _lo_19780, _start_19767, D, G, ) = kernel_7fc7024ed2f644e1bab1af96190ec900(__D_reached_19782_new_19808, ___D_reached_19782_new_19808_use_dense_19854, __D_bucket_19768_prev_19800, __active_19801_alt_19832, _G_stored_19860, _G_stored_19873, _active_19801, _bucket_19778, _delta_19766, _hi_19781, _lo_19780, _start_19767, D, G, ___D_reached_19782_new_19808_alt_19849, finch_size(__D_reached_19782_new_19808, 0), finch_size(__D_reached_19782_new_19808, 1))
                            else
                                ___D_reached_19782_new_19808_to_sparse_19866 = glam_release!(___D_reached_19782_new_19808_to_sparse_19866, glam_args)
                            end
                        else
                            ___D_reached_19782_new_19808_alt_19849 = glam_release!(___D_reached_19782_new_19808_alt_19849, glam_args)
                            ___D_reached_19782_new_19808_alt_19849 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_19801, 0), finch_size(G, 1), ))
                            (___D_reached_19782_new_19808_alt_19849, ___D_reached_19782_new_19808_use_dense_19854, __D_bucket_19768_prev_19800, __D_reached_19782_new_19808, __active_19801_alt_19832, _G_stored_19860, _G_stored_19873, _active_19801, _bucket_19778, _delta_19766, _hi_19781, _lo_19780, _start_19767, D, G, ) = kernel_6cfa7c7a55564d8396fe2db740c015f6(_active_19801, G, ___D_reached_19782_new_19808_use_dense_19854, __D_bucket_19768_prev_19800, __D_reached_19782_new_19808, __active_19801_alt_19832, _G_stored_19860, _G_stored_19873, _bucket_19778, _delta_19766, _hi_19781, _lo_19780, _start_19767, D, ___D_reached_19782_new_19808_alt_19849, finch_size(_active_19801, 0), finch_size(_active_19801, 1), finch_size(G, 1))
                        end
                        ___D_reached_19782_new_19808_in_dense_19852 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___D_reached_19782_new_19808_alt_19849, ___D_reached_19782_new_19808_in_dense_19852, __D_bucket_19768_prev_19800, __D_reached_19782_new_19808, __active_19801_alt_19832, _G_stored_19860, _G_stored_19873, _active_19801, _bucket_19778, _delta_19766, _hi_19781, _lo_19780, _start_19767, D, G, ) = kernel_071eb24bf66845ecbb0ee37c68bbcf40(___D_reached_19782_new_19808_use_dense_19854, ___D_reached_19782_new_19808_alt_19849, __D_bucket_19768_prev_19800, __D_reached_19782_new_19808, __active_19801_alt_19832, _G_stored_19860, _G_stored_19873, _active_19801, _bucket_19778, _delta_19766, _hi_19781, _lo_19780, _start_19767, D, G, ___D_reached_19782_new_19808_in_dense_19852)
                        ___D_reached_19782_new_19808_use_dense_19854 = glam_release!(___D_reached_19782_new_19808_use_dense_19854, glam_args)
                    else
                        __active_19801_in_dense_19835 = glam_release!(__active_19801_in_dense_19835, glam_args)
                        ___D_reached_19782_new_19808_size_19868 = glam_size(__D_reached_19782_new_19808, 0)
                        ___D_reached_19782_new_19808_size_19869 = glam_size(__D_reached_19782_new_19808, 1)
                        ___active_19801_alt_19832_size_19870 = glam_size(__active_19801_alt_19832, 0)
                        ___active_19801_alt_19832_stored_19871 = glam_dimension_size(__active_19801_alt_19832, 1)
                        _G_size_19872 = glam_size(G, 0)
                        ___D_reached_19782_new_19808_est_19874 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        ___D_reached_19782_new_19808_use_dense_19867 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___D_reached_19782_new_19808_alt_19849, ___D_reached_19782_new_19808_use_dense_19867, __D_bucket_19768_prev_19800, __D_reached_19782_new_19808, __active_19801_alt_19832, _G_stored_19860, _G_stored_19873, _active_19801, _bucket_19778, _delta_19766, _hi_19781, _lo_19780, _start_19767, D, G, ) = kernel_c60d8c90d652417d987b3f3202bab713(___active_19801_alt_19832_size_19870, ___active_19801_alt_19832_stored_19871, _G_size_19872, _G_stored_19873, ___D_reached_19782_new_19808_size_19868, ___D_reached_19782_new_19808_size_19869, ___D_reached_19782_new_19808_alt_19849, __D_bucket_19768_prev_19800, __D_reached_19782_new_19808, __active_19801_alt_19832, _G_stored_19860, _active_19801, _bucket_19778, _delta_19766, _hi_19781, _lo_19780, _start_19767, D, G, ___D_reached_19782_new_19808_est_19874, ___D_reached_19782_new_19808_use_dense_19867)
                        ___D_reached_19782_new_19808_est_19874 = glam_release!(___D_reached_19782_new_19808_est_19874, glam_args)
                        ___D_reached_19782_new_19808_size_19868 = glam_release!(___D_reached_19782_new_19808_size_19868, glam_args)
                        ___D_reached_19782_new_19808_size_19869 = glam_release!(___D_reached_19782_new_19808_size_19869, glam_args)
                        ___active_19801_alt_19832_size_19870 = glam_release!(___active_19801_alt_19832_size_19870, glam_args)
                        ___active_19801_alt_19832_stored_19871 = glam_release!(___active_19801_alt_19832_stored_19871, glam_args)
                        _G_size_19872 = glam_release!(_G_size_19872, glam_args)
                        if ___D_reached_19782_new_19808_use_dense_19867[]
                            ___D_reached_19782_new_19808_nnz_count_19853 = glam_release!(___D_reached_19782_new_19808_nnz_count_19853, glam_args)
                            __D_reached_19782_new_19808 = glam_release!(__D_reached_19782_new_19808, glam_args)
                            __D_reached_19782_new_19808 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_19801_alt_19832, 0), finch_size(G, 1), ))
                            ___D_reached_19782_new_19808_nnz_count_19853 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            (___D_reached_19782_new_19808_alt_19849, __D_bucket_19768_prev_19800, __D_reached_19782_new_19808, __active_19801_alt_19832, _G_stored_19860, _G_stored_19873, _active_19801, _bucket_19778, _delta_19766, _hi_19781, _lo_19780, _start_19767, D, G, ___D_reached_19782_new_19808_nnz_count_19853, ) = kernel_66377094f85e4d7b8236ba0ab39b8f23(__active_19801_alt_19832, G, ___D_reached_19782_new_19808_alt_19849, __D_bucket_19768_prev_19800, _G_stored_19860, _G_stored_19873, _active_19801, _bucket_19778, _delta_19766, _hi_19781, _lo_19780, _start_19767, D, __D_reached_19782_new_19808, ___D_reached_19782_new_19808_nnz_count_19853, finch_size(__active_19801_alt_19832, 0), finch_size(__active_19801_alt_19832, 1), finch_size(G, 1))
                            ___D_reached_19782_new_19808_use_dense_19867 = glam_release!(___D_reached_19782_new_19808_use_dense_19867, glam_args)
                            ___D_reached_19782_new_19808_stored_19875 = glam_nnz(__D_reached_19782_new_19808, ___D_reached_19782_new_19808_nnz_count_19853, 0)
                            ___D_reached_19782_new_19808_stored_19876 = glam_nnz(__D_reached_19782_new_19808, ___D_reached_19782_new_19808_nnz_count_19853, 1)
                            ___D_reached_19782_new_19808_size_19877 = glam_size(__D_reached_19782_new_19808, 0)
                            ___D_reached_19782_new_19808_size_19878 = glam_size(__D_reached_19782_new_19808, 1)
                            ___D_reached_19782_new_19808_use_dense_19867 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            ___D_reached_19782_new_19808_to_sparse_19879 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (___D_reached_19782_new_19808_alt_19849, ___D_reached_19782_new_19808_to_sparse_19879, ___D_reached_19782_new_19808_use_dense_19867, __D_bucket_19768_prev_19800, __D_reached_19782_new_19808, __active_19801_alt_19832, _G_stored_19860, _G_stored_19873, _active_19801, _bucket_19778, _delta_19766, _hi_19781, _lo_19780, _start_19767, D, G, ) = kernel_5b8581e894ea4f0d9604e3c59ffdc637(___D_reached_19782_new_19808_stored_19875, ___D_reached_19782_new_19808_stored_19876, ___D_reached_19782_new_19808_size_19877, ___D_reached_19782_new_19808_size_19878, ___D_reached_19782_new_19808_alt_19849, __D_bucket_19768_prev_19800, __D_reached_19782_new_19808, __active_19801_alt_19832, _G_stored_19860, _G_stored_19873, _active_19801, _bucket_19778, _delta_19766, _hi_19781, _lo_19780, _start_19767, D, G, ___D_reached_19782_new_19808_use_dense_19867, ___D_reached_19782_new_19808_to_sparse_19879)
                            ___D_reached_19782_new_19808_size_19877 = glam_release!(___D_reached_19782_new_19808_size_19877, glam_args)
                            ___D_reached_19782_new_19808_size_19878 = glam_release!(___D_reached_19782_new_19808_size_19878, glam_args)
                            ___D_reached_19782_new_19808_stored_19875 = glam_release!(___D_reached_19782_new_19808_stored_19875, glam_args)
                            ___D_reached_19782_new_19808_stored_19876 = glam_release!(___D_reached_19782_new_19808_stored_19876, glam_args)
                            if ___D_reached_19782_new_19808_to_sparse_19879[]
                                ___D_reached_19782_new_19808_to_sparse_19879 = glam_release!(___D_reached_19782_new_19808_to_sparse_19879, glam_args)
                                ___D_reached_19782_new_19808_alt_19849 = glam_release!(___D_reached_19782_new_19808_alt_19849, glam_args)
                                ___D_reached_19782_new_19808_alt_19849 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_reached_19782_new_19808, 0), finch_size(__D_reached_19782_new_19808, 1), ))
                                (___D_reached_19782_new_19808_alt_19849, ___D_reached_19782_new_19808_use_dense_19867, __D_bucket_19768_prev_19800, __D_reached_19782_new_19808, __active_19801_alt_19832, _G_stored_19860, _G_stored_19873, _active_19801, _bucket_19778, _delta_19766, _hi_19781, _lo_19780, _start_19767, D, G, ) = kernel_7fc7024ed2f644e1bab1af96190ec900(__D_reached_19782_new_19808, ___D_reached_19782_new_19808_use_dense_19867, __D_bucket_19768_prev_19800, __active_19801_alt_19832, _G_stored_19860, _G_stored_19873, _active_19801, _bucket_19778, _delta_19766, _hi_19781, _lo_19780, _start_19767, D, G, ___D_reached_19782_new_19808_alt_19849, finch_size(__D_reached_19782_new_19808, 0), finch_size(__D_reached_19782_new_19808, 1))
                            else
                                ___D_reached_19782_new_19808_to_sparse_19879 = glam_release!(___D_reached_19782_new_19808_to_sparse_19879, glam_args)
                            end
                        else
                            ___D_reached_19782_new_19808_alt_19849 = glam_release!(___D_reached_19782_new_19808_alt_19849, glam_args)
                            ___D_reached_19782_new_19808_alt_19849 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__active_19801_alt_19832, 0), finch_size(G, 1), ))
                            (___D_reached_19782_new_19808_alt_19849, ___D_reached_19782_new_19808_use_dense_19867, __D_bucket_19768_prev_19800, __D_reached_19782_new_19808, __active_19801_alt_19832, _G_stored_19860, _G_stored_19873, _active_19801, _bucket_19778, _delta_19766, _hi_19781, _lo_19780, _start_19767, D, G, ) = kernel_804034800a0a4b528ff5c17ece5fff7c(__active_19801_alt_19832, G, ___D_reached_19782_new_19808_use_dense_19867, __D_bucket_19768_prev_19800, __D_reached_19782_new_19808, _G_stored_19860, _G_stored_19873, _active_19801, _bucket_19778, _delta_19766, _hi_19781, _lo_19780, _start_19767, D, ___D_reached_19782_new_19808_alt_19849, finch_size(__active_19801_alt_19832, 0), finch_size(__active_19801_alt_19832, 1), finch_size(G, 1))
                        end
                        ___D_reached_19782_new_19808_in_dense_19852 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___D_reached_19782_new_19808_alt_19849, ___D_reached_19782_new_19808_in_dense_19852, __D_bucket_19768_prev_19800, __D_reached_19782_new_19808, __active_19801_alt_19832, _G_stored_19860, _G_stored_19873, _active_19801, _bucket_19778, _delta_19766, _hi_19781, _lo_19780, _start_19767, D, G, ) = kernel_071eb24bf66845ecbb0ee37c68bbcf40(___D_reached_19782_new_19808_use_dense_19867, ___D_reached_19782_new_19808_alt_19849, __D_bucket_19768_prev_19800, __D_reached_19782_new_19808, __active_19801_alt_19832, _G_stored_19860, _G_stored_19873, _active_19801, _bucket_19778, _delta_19766, _hi_19781, _lo_19780, _start_19767, D, G, ___D_reached_19782_new_19808_in_dense_19852)
                        ___D_reached_19782_new_19808_use_dense_19867 = glam_release!(___D_reached_19782_new_19808_use_dense_19867, glam_args)
                    end
                    if ___D_reached_19782_new_19808_in_dense_19852[]
                        (___D_reached_19782_new_19808_alt_19849, ___D_reached_19782_new_19808_in_dense_19852, __D_bucket_19768_prev_19800, __D_reached_19782_new_19808, __active_19801_alt_19832, _G_stored_19860, _G_stored_19873, _active_19801, _bucket_19778, _delta_19766, _hi_19781, _lo_19780, _start_19767, D, G, ) = kernel_e1e7d5a5d161459291512252bdb1eea3(D, __D_reached_19782_new_19808, ___D_reached_19782_new_19808_alt_19849, ___D_reached_19782_new_19808_in_dense_19852, __D_bucket_19768_prev_19800, __active_19801_alt_19832, _G_stored_19860, _G_stored_19873, _active_19801, _bucket_19778, _delta_19766, _hi_19781, _lo_19780, _start_19767, G, finch_size(D, 0), finch_size(D, 1))
                        __active_19801_size_19838 = glam_size(_active_19801, 0)
                        __active_19801_size_19839 = glam_size(_active_19801, 1)
                        ___D_reached_19782_new_19808_stored_19840 = glam_nnz(__D_reached_19782_new_19808, ___D_reached_19782_new_19808_nnz_count_19853, 0)
                        ___D_reached_19782_new_19808_stored_19841 = glam_nnz(__D_reached_19782_new_19808, ___D_reached_19782_new_19808_nnz_count_19853, 1)
                        __active_19801_est_19842 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        __active_19801_use_dense_19837 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___D_reached_19782_new_19808_alt_19849, ___D_reached_19782_new_19808_in_dense_19852, __D_bucket_19768_prev_19800, __D_reached_19782_new_19808, __active_19801_alt_19832, __active_19801_use_dense_19837, _G_stored_19860, _G_stored_19873, _active_19801, _bucket_19778, _delta_19766, _hi_19781, _lo_19780, _start_19767, D, G, ) = kernel_f326ccbf0758431298988eedf9052c05(___D_reached_19782_new_19808_stored_19840, ___D_reached_19782_new_19808_stored_19841, __active_19801_size_19838, __active_19801_size_19839, ___D_reached_19782_new_19808_alt_19849, ___D_reached_19782_new_19808_in_dense_19852, __D_bucket_19768_prev_19800, __D_reached_19782_new_19808, __active_19801_alt_19832, _G_stored_19860, _G_stored_19873, _active_19801, _bucket_19778, _delta_19766, _hi_19781, _lo_19780, _start_19767, D, G, __active_19801_est_19842, __active_19801_use_dense_19837)
                        ___D_reached_19782_new_19808_stored_19840 = glam_release!(___D_reached_19782_new_19808_stored_19840, glam_args)
                        ___D_reached_19782_new_19808_stored_19841 = glam_release!(___D_reached_19782_new_19808_stored_19841, glam_args)
                        __active_19801_est_19842 = glam_release!(__active_19801_est_19842, glam_args)
                        __active_19801_size_19838 = glam_release!(__active_19801_size_19838, glam_args)
                        __active_19801_size_19839 = glam_release!(__active_19801_size_19839, glam_args)
                        if __active_19801_use_dense_19837[]
                            __active_19801_nnz_count_19836 = glam_release!(__active_19801_nnz_count_19836, glam_args)
                            _active_19801 = glam_release!(_active_19801, glam_args)
                            _active_19801 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__D_reached_19782_new_19808, 0), finch_size(__D_reached_19782_new_19808, 1), ))
                            __active_19801_nnz_count_19836 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            (___D_reached_19782_new_19808_alt_19849, ___D_reached_19782_new_19808_in_dense_19852, __D_bucket_19768_prev_19800, __D_reached_19782_new_19808, __active_19801_alt_19832, _G_stored_19860, _G_stored_19873, _active_19801, _bucket_19778, _delta_19766, _hi_19781, _lo_19780, _start_19767, D, G, __active_19801_nnz_count_19836, ) = kernel_c6f98dbfb5804a86ab75cf7f7a781314(__D_reached_19782_new_19808, __D_bucket_19768_prev_19800, D, _lo_19780, _hi_19781, ___D_reached_19782_new_19808_alt_19849, ___D_reached_19782_new_19808_in_dense_19852, __active_19801_alt_19832, _G_stored_19860, _G_stored_19873, _bucket_19778, _delta_19766, _start_19767, G, _active_19801, __active_19801_nnz_count_19836, finch_size(__D_reached_19782_new_19808, 0), finch_size(__D_reached_19782_new_19808, 1))
                            __active_19801_use_dense_19837 = glam_release!(__active_19801_use_dense_19837, glam_args)
                            __active_19801_stored_19843 = glam_nnz(_active_19801, __active_19801_nnz_count_19836, 0)
                            __active_19801_stored_19844 = glam_nnz(_active_19801, __active_19801_nnz_count_19836, 1)
                            __active_19801_size_19845 = glam_size(_active_19801, 0)
                            __active_19801_size_19846 = glam_size(_active_19801, 1)
                            __active_19801_use_dense_19837 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            __active_19801_to_sparse_19847 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (___D_reached_19782_new_19808_alt_19849, ___D_reached_19782_new_19808_in_dense_19852, __D_bucket_19768_prev_19800, __D_reached_19782_new_19808, __active_19801_alt_19832, __active_19801_to_sparse_19847, __active_19801_use_dense_19837, _G_stored_19860, _G_stored_19873, _active_19801, _bucket_19778, _delta_19766, _hi_19781, _lo_19780, _start_19767, D, G, ) = kernel_69ed58accb144bc1b7d155538cc1cf58(__active_19801_stored_19843, __active_19801_stored_19844, __active_19801_size_19845, __active_19801_size_19846, ___D_reached_19782_new_19808_alt_19849, ___D_reached_19782_new_19808_in_dense_19852, __D_bucket_19768_prev_19800, __D_reached_19782_new_19808, __active_19801_alt_19832, _G_stored_19860, _G_stored_19873, _active_19801, _bucket_19778, _delta_19766, _hi_19781, _lo_19780, _start_19767, D, G, __active_19801_use_dense_19837, __active_19801_to_sparse_19847)
                            __active_19801_size_19845 = glam_release!(__active_19801_size_19845, glam_args)
                            __active_19801_size_19846 = glam_release!(__active_19801_size_19846, glam_args)
                            __active_19801_stored_19843 = glam_release!(__active_19801_stored_19843, glam_args)
                            __active_19801_stored_19844 = glam_release!(__active_19801_stored_19844, glam_args)
                            if __active_19801_to_sparse_19847[]
                                __active_19801_to_sparse_19847 = glam_release!(__active_19801_to_sparse_19847, glam_args)
                                __active_19801_alt_19832 = glam_release!(__active_19801_alt_19832, glam_args)
                                __active_19801_alt_19832 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_19801, 0), finch_size(_active_19801, 1), ))
                                (___D_reached_19782_new_19808_alt_19849, ___D_reached_19782_new_19808_in_dense_19852, __D_bucket_19768_prev_19800, __D_reached_19782_new_19808, __active_19801_alt_19832, __active_19801_use_dense_19837, _G_stored_19860, _G_stored_19873, _active_19801, _bucket_19778, _delta_19766, _hi_19781, _lo_19780, _start_19767, D, G, ) = kernel_21a3f89994d94466a5aa66f4556981bd(_active_19801, ___D_reached_19782_new_19808_alt_19849, ___D_reached_19782_new_19808_in_dense_19852, __D_bucket_19768_prev_19800, __D_reached_19782_new_19808, __active_19801_use_dense_19837, _G_stored_19860, _G_stored_19873, _bucket_19778, _delta_19766, _hi_19781, _lo_19780, _start_19767, D, G, __active_19801_alt_19832, finch_size(_active_19801, 0), finch_size(_active_19801, 1))
                            else
                                __active_19801_to_sparse_19847 = glam_release!(__active_19801_to_sparse_19847, glam_args)
                            end
                        else
                            __active_19801_alt_19832 = glam_release!(__active_19801_alt_19832, glam_args)
                            __active_19801_alt_19832 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_reached_19782_new_19808, 0), finch_size(__D_reached_19782_new_19808, 1), ))
                            (___D_reached_19782_new_19808_alt_19849, ___D_reached_19782_new_19808_in_dense_19852, __D_bucket_19768_prev_19800, __D_reached_19782_new_19808, __active_19801_alt_19832, __active_19801_use_dense_19837, _G_stored_19860, _G_stored_19873, _active_19801, _bucket_19778, _delta_19766, _hi_19781, _lo_19780, _start_19767, D, G, ) = kernel_3ea94010cd9a481cad6570929d68329c(__D_reached_19782_new_19808, __D_bucket_19768_prev_19800, D, _lo_19780, _hi_19781, ___D_reached_19782_new_19808_alt_19849, ___D_reached_19782_new_19808_in_dense_19852, __active_19801_use_dense_19837, _G_stored_19860, _G_stored_19873, _active_19801, _bucket_19778, _delta_19766, _start_19767, G, __active_19801_alt_19832, finch_size(__D_reached_19782_new_19808, 0), finch_size(__D_reached_19782_new_19808, 1))
                        end
                    else
                        (___D_reached_19782_new_19808_alt_19849, ___D_reached_19782_new_19808_in_dense_19852, __D_bucket_19768_prev_19800, __D_reached_19782_new_19808, __active_19801_alt_19832, _G_stored_19860, _G_stored_19873, _active_19801, _bucket_19778, _delta_19766, _hi_19781, _lo_19780, _start_19767, D, G, ) = kernel_d4edcd556ef74a618316681da34689ed(D, ___D_reached_19782_new_19808_alt_19849, ___D_reached_19782_new_19808_in_dense_19852, __D_bucket_19768_prev_19800, __D_reached_19782_new_19808, __active_19801_alt_19832, _G_stored_19860, _G_stored_19873, _active_19801, _bucket_19778, _delta_19766, _hi_19781, _lo_19780, _start_19767, G, finch_size(D, 0), finch_size(D, 1))
                        __active_19801_size_19838 = glam_size(_active_19801, 0)
                        __active_19801_size_19839 = glam_size(_active_19801, 1)
                        ___D_reached_19782_new_19808_stored_19840 = glam_dimension_size(___D_reached_19782_new_19808_alt_19849, 0)
                        ___D_reached_19782_new_19808_stored_19841 = glam_dimension_size(___D_reached_19782_new_19808_alt_19849, 1)
                        __active_19801_est_19842 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        __active_19801_use_dense_19837 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___D_reached_19782_new_19808_alt_19849, ___D_reached_19782_new_19808_in_dense_19852, __D_bucket_19768_prev_19800, __D_reached_19782_new_19808, __active_19801_alt_19832, __active_19801_use_dense_19837, _G_stored_19860, _G_stored_19873, _active_19801, _bucket_19778, _delta_19766, _hi_19781, _lo_19780, _start_19767, D, G, ) = kernel_f326ccbf0758431298988eedf9052c05(___D_reached_19782_new_19808_stored_19840, ___D_reached_19782_new_19808_stored_19841, __active_19801_size_19838, __active_19801_size_19839, ___D_reached_19782_new_19808_alt_19849, ___D_reached_19782_new_19808_in_dense_19852, __D_bucket_19768_prev_19800, __D_reached_19782_new_19808, __active_19801_alt_19832, _G_stored_19860, _G_stored_19873, _active_19801, _bucket_19778, _delta_19766, _hi_19781, _lo_19780, _start_19767, D, G, __active_19801_est_19842, __active_19801_use_dense_19837)
                        ___D_reached_19782_new_19808_stored_19840 = glam_release!(___D_reached_19782_new_19808_stored_19840, glam_args)
                        ___D_reached_19782_new_19808_stored_19841 = glam_release!(___D_reached_19782_new_19808_stored_19841, glam_args)
                        __active_19801_est_19842 = glam_release!(__active_19801_est_19842, glam_args)
                        __active_19801_size_19838 = glam_release!(__active_19801_size_19838, glam_args)
                        __active_19801_size_19839 = glam_release!(__active_19801_size_19839, glam_args)
                        if __active_19801_use_dense_19837[]
                            __active_19801_nnz_count_19836 = glam_release!(__active_19801_nnz_count_19836, glam_args)
                            _active_19801 = glam_release!(_active_19801, glam_args)
                            _active_19801 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(___D_reached_19782_new_19808_alt_19849, 0), finch_size(___D_reached_19782_new_19808_alt_19849, 1), ))
                            __active_19801_nnz_count_19836 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            (___D_reached_19782_new_19808_alt_19849, ___D_reached_19782_new_19808_in_dense_19852, __D_bucket_19768_prev_19800, __D_reached_19782_new_19808, __active_19801_alt_19832, _G_stored_19860, _G_stored_19873, _active_19801, _bucket_19778, _delta_19766, _hi_19781, _lo_19780, _start_19767, D, G, __active_19801_nnz_count_19836, ) = kernel_25f5f3eba1d24fc3bb0df27217f7e22c(___D_reached_19782_new_19808_alt_19849, __D_bucket_19768_prev_19800, D, _lo_19780, _hi_19781, ___D_reached_19782_new_19808_in_dense_19852, __D_reached_19782_new_19808, __active_19801_alt_19832, _G_stored_19860, _G_stored_19873, _bucket_19778, _delta_19766, _start_19767, G, _active_19801, __active_19801_nnz_count_19836, finch_size(___D_reached_19782_new_19808_alt_19849, 0), finch_size(___D_reached_19782_new_19808_alt_19849, 1))
                            __active_19801_use_dense_19837 = glam_release!(__active_19801_use_dense_19837, glam_args)
                            __active_19801_stored_19843 = glam_nnz(_active_19801, __active_19801_nnz_count_19836, 0)
                            __active_19801_stored_19844 = glam_nnz(_active_19801, __active_19801_nnz_count_19836, 1)
                            __active_19801_size_19845 = glam_size(_active_19801, 0)
                            __active_19801_size_19846 = glam_size(_active_19801, 1)
                            __active_19801_use_dense_19837 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            __active_19801_to_sparse_19847 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (___D_reached_19782_new_19808_alt_19849, ___D_reached_19782_new_19808_in_dense_19852, __D_bucket_19768_prev_19800, __D_reached_19782_new_19808, __active_19801_alt_19832, __active_19801_to_sparse_19847, __active_19801_use_dense_19837, _G_stored_19860, _G_stored_19873, _active_19801, _bucket_19778, _delta_19766, _hi_19781, _lo_19780, _start_19767, D, G, ) = kernel_69ed58accb144bc1b7d155538cc1cf58(__active_19801_stored_19843, __active_19801_stored_19844, __active_19801_size_19845, __active_19801_size_19846, ___D_reached_19782_new_19808_alt_19849, ___D_reached_19782_new_19808_in_dense_19852, __D_bucket_19768_prev_19800, __D_reached_19782_new_19808, __active_19801_alt_19832, _G_stored_19860, _G_stored_19873, _active_19801, _bucket_19778, _delta_19766, _hi_19781, _lo_19780, _start_19767, D, G, __active_19801_use_dense_19837, __active_19801_to_sparse_19847)
                            __active_19801_size_19845 = glam_release!(__active_19801_size_19845, glam_args)
                            __active_19801_size_19846 = glam_release!(__active_19801_size_19846, glam_args)
                            __active_19801_stored_19843 = glam_release!(__active_19801_stored_19843, glam_args)
                            __active_19801_stored_19844 = glam_release!(__active_19801_stored_19844, glam_args)
                            if __active_19801_to_sparse_19847[]
                                __active_19801_to_sparse_19847 = glam_release!(__active_19801_to_sparse_19847, glam_args)
                                __active_19801_alt_19832 = glam_release!(__active_19801_alt_19832, glam_args)
                                __active_19801_alt_19832 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_19801, 0), finch_size(_active_19801, 1), ))
                                (___D_reached_19782_new_19808_alt_19849, ___D_reached_19782_new_19808_in_dense_19852, __D_bucket_19768_prev_19800, __D_reached_19782_new_19808, __active_19801_alt_19832, __active_19801_use_dense_19837, _G_stored_19860, _G_stored_19873, _active_19801, _bucket_19778, _delta_19766, _hi_19781, _lo_19780, _start_19767, D, G, ) = kernel_21a3f89994d94466a5aa66f4556981bd(_active_19801, ___D_reached_19782_new_19808_alt_19849, ___D_reached_19782_new_19808_in_dense_19852, __D_bucket_19768_prev_19800, __D_reached_19782_new_19808, __active_19801_use_dense_19837, _G_stored_19860, _G_stored_19873, _bucket_19778, _delta_19766, _hi_19781, _lo_19780, _start_19767, D, G, __active_19801_alt_19832, finch_size(_active_19801, 0), finch_size(_active_19801, 1))
                            else
                                __active_19801_to_sparse_19847 = glam_release!(__active_19801_to_sparse_19847, glam_args)
                            end
                        else
                            __active_19801_alt_19832 = glam_release!(__active_19801_alt_19832, glam_args)
                            __active_19801_alt_19832 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(___D_reached_19782_new_19808_alt_19849, 0), finch_size(___D_reached_19782_new_19808_alt_19849, 1), ))
                            (___D_reached_19782_new_19808_alt_19849, ___D_reached_19782_new_19808_in_dense_19852, __D_bucket_19768_prev_19800, __D_reached_19782_new_19808, __active_19801_alt_19832, __active_19801_use_dense_19837, _G_stored_19860, _G_stored_19873, _active_19801, _bucket_19778, _delta_19766, _hi_19781, _lo_19780, _start_19767, D, G, ) = kernel_08b003c8e75344eeb4a35b56e4ccb2fd(___D_reached_19782_new_19808_alt_19849, __D_bucket_19768_prev_19800, D, _lo_19780, _hi_19781, ___D_reached_19782_new_19808_in_dense_19852, __D_reached_19782_new_19808, __active_19801_use_dense_19837, _G_stored_19860, _G_stored_19873, _active_19801, _bucket_19778, _delta_19766, _start_19767, G, __active_19801_alt_19832, finch_size(___D_reached_19782_new_19808_alt_19849, 0), finch_size(___D_reached_19782_new_19808_alt_19849, 1))
                        end
                    end
                    __active_19801_in_dense_19835 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (___D_reached_19782_new_19808_alt_19849, ___D_reached_19782_new_19808_in_dense_19852, __D_bucket_19768_prev_19800, __D_reached_19782_new_19808, __active_19801_alt_19832, __active_19801_in_dense_19835, __active_19801_use_dense_19837, _G_stored_19860, _G_stored_19873, _active_19801, _bucket_19778, _delta_19766, _hi_19781, _lo_19780, _start_19767, D, G, ) = kernel_1298b1ed5e314e9cad7a7db2364aa04d(__active_19801_use_dense_19837, ___D_reached_19782_new_19808_alt_19849, ___D_reached_19782_new_19808_in_dense_19852, __D_bucket_19768_prev_19800, __D_reached_19782_new_19808, __active_19801_alt_19832, _G_stored_19860, _G_stored_19873, _active_19801, _bucket_19778, _delta_19766, _hi_19781, _lo_19780, _start_19767, D, G, __active_19801_in_dense_19835)
                    if __active_19801_use_dense_19837[]
                        __active_19801_use_dense_19837 = glam_release!(__active_19801_use_dense_19837, glam_args)
                        _changed_19809 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___D_reached_19782_new_19808_alt_19849, ___D_reached_19782_new_19808_in_dense_19852, __D_bucket_19768_prev_19800, __D_reached_19782_new_19808, __active_19801_alt_19832, __active_19801_in_dense_19835, _G_stored_19860, _G_stored_19873, _active_19801, _bucket_19778, _changed_19809, _delta_19766, _hi_19781, _lo_19780, _start_19767, D, G, ) = kernel_5aec59bca55c4c8fa5d8594eaae61801(_active_19801, D, _lo_19780, _hi_19781, __D_bucket_19768_prev_19800, ___D_reached_19782_new_19808_alt_19849, ___D_reached_19782_new_19808_in_dense_19852, __D_reached_19782_new_19808, __active_19801_alt_19832, __active_19801_in_dense_19835, _G_stored_19860, _G_stored_19873, _bucket_19778, _delta_19766, _start_19767, G, _changed_19809, finch_size(_active_19801, 0), finch_size(_active_19801, 1))
                    else
                        __active_19801_use_dense_19837 = glam_release!(__active_19801_use_dense_19837, glam_args)
                        _changed_19809 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___D_reached_19782_new_19808_alt_19849, ___D_reached_19782_new_19808_in_dense_19852, __D_bucket_19768_prev_19800, __D_reached_19782_new_19808, __active_19801_alt_19832, __active_19801_in_dense_19835, _G_stored_19860, _G_stored_19873, _active_19801, _bucket_19778, _changed_19809, _delta_19766, _hi_19781, _lo_19780, _start_19767, D, G, ) = kernel_a2abfb6819f1414687d9ab54e9ef6fdc(__active_19801_alt_19832, D, _lo_19780, _hi_19781, __D_bucket_19768_prev_19800, ___D_reached_19782_new_19808_alt_19849, ___D_reached_19782_new_19808_in_dense_19852, __D_reached_19782_new_19808, __active_19801_in_dense_19835, _G_stored_19860, _G_stored_19873, _active_19801, _bucket_19778, _delta_19766, _start_19767, G, _changed_19809, finch_size(__active_19801_alt_19832, 0), finch_size(__active_19801_alt_19832, 1))
                    end
                end
                _changed_19809 = glam_release!(_changed_19809, glam_args)
                __active_19801_in_alt_19848 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (___D_reached_19782_new_19808_alt_19849, ___D_reached_19782_new_19808_in_dense_19852, __D_reached_19782_new_19808, __active_19801_alt_19832, __active_19801_in_alt_19848, _G_stored_19860, _G_stored_19873, _bucket_19778, _delta_19766, _start_19767, D, G, ) = kernel_0c77dcffeae04c5b971c29a51f20dc10(__active_19801_in_dense_19835, ___D_reached_19782_new_19808_alt_19849, ___D_reached_19782_new_19808_in_dense_19852, __D_reached_19782_new_19808, __active_19801_alt_19832, _G_stored_19860, _G_stored_19873, _bucket_19778, _delta_19766, _start_19767, D, G, __active_19801_in_alt_19848)
                __D_bucket_19768_prev_19800 = glam_release!(__D_bucket_19768_prev_19800, glam_args)
                __active_19801_in_dense_19835 = glam_release!(__active_19801_in_dense_19835, glam_args)
                __active_19801_nnz_count_19836 = glam_release!(__active_19801_nnz_count_19836, glam_args)
                _active_19801 = glam_release!(_active_19801, glam_args)
                _hi_19781 = glam_release!(_hi_19781, glam_args)
                _lo_19780 = glam_release!(_lo_19780, glam_args)
                if __active_19801_in_alt_19848[]
                    __active_19801_in_alt_19848 = glam_release!(__active_19801_in_alt_19848, glam_args)
                else
                    __active_19801_in_alt_19848 = glam_release!(__active_19801_in_alt_19848, glam_args)
                end
                ___D_reached_19782_new_19808_in_alt_19880 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (___D_reached_19782_new_19808_alt_19849, ___D_reached_19782_new_19808_in_alt_19880, __D_reached_19782_new_19808, __active_19801_alt_19832, _G_stored_19860, _G_stored_19873, _bucket_19778, _delta_19766, _start_19767, D, G, ) = kernel_55e713e048314cdda505cc48153a9496(___D_reached_19782_new_19808_in_dense_19852, ___D_reached_19782_new_19808_alt_19849, __D_reached_19782_new_19808, __active_19801_alt_19832, _G_stored_19860, _G_stored_19873, _bucket_19778, _delta_19766, _start_19767, D, G, ___D_reached_19782_new_19808_in_alt_19880)
                ___D_reached_19782_new_19808_in_dense_19852 = glam_release!(___D_reached_19782_new_19808_in_dense_19852, glam_args)
                if ___D_reached_19782_new_19808_in_alt_19880[]
                    ___D_reached_19782_new_19808_in_alt_19880 = glam_release!(___D_reached_19782_new_19808_in_alt_19880, glam_args)
                    ___D_reached_19782_new_19808_nnz_count_19853 = glam_release!(___D_reached_19782_new_19808_nnz_count_19853, glam_args)
                    __D_reached_19782_new_19808 = glam_release!(__D_reached_19782_new_19808, glam_args)
                    __D_reached_19782_new_19808 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(___D_reached_19782_new_19808_alt_19849, 0), finch_size(___D_reached_19782_new_19808_alt_19849, 1), ))
                    ___D_reached_19782_new_19808_nnz_count_19853 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    (___D_reached_19782_new_19808_alt_19849, __D_reached_19782_new_19808, __active_19801_alt_19832, _G_stored_19860, _G_stored_19873, _bucket_19778, _delta_19766, _start_19767, D, G, ___D_reached_19782_new_19808_nnz_count_19853, ) = kernel_aaa4e9d903f444b1af81f95cd01c2ee5(___D_reached_19782_new_19808_alt_19849, __active_19801_alt_19832, _G_stored_19860, _G_stored_19873, _bucket_19778, _delta_19766, _start_19767, D, G, __D_reached_19782_new_19808, ___D_reached_19782_new_19808_nnz_count_19853, finch_size(___D_reached_19782_new_19808_alt_19849, 0), finch_size(___D_reached_19782_new_19808_alt_19849, 1))
                else
                    ___D_reached_19782_new_19808_in_alt_19880 = glam_release!(___D_reached_19782_new_19808_in_alt_19880, glam_args)
                end
                _remaining_19779 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _condition_19785 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (___D_reached_19782_new_19808_alt_19849, __D_reached_19782_new_19808, __active_19801_alt_19832, _G_stored_19860, _G_stored_19873, _bucket_19778, _condition_19785, _delta_19766, _start_19767, D, G, ) = kernel_c6af5f9ae2384e54b2e1186f7d7297db(_bucket_19778, D, _start_19767, _delta_19766, ___D_reached_19782_new_19808_alt_19849, __D_reached_19782_new_19808, __active_19801_alt_19832, _G_stored_19860, _G_stored_19873, G, _remaining_19779, _condition_19785, finch_size(D, 0), finch_size(D, 1))
                _remaining_19779 = glam_release!(_remaining_19779, glam_args)
            end
            _condition_19785 = glam_release!(_condition_19785, glam_args)
            ___D_reached_19782_new_19808_alt_19849 = glam_release!(___D_reached_19782_new_19808_alt_19849, glam_args)
            ___D_reached_19782_new_19808_nnz_count_19853 = glam_release!(___D_reached_19782_new_19808_nnz_count_19853, glam_args)
            __D_reached_19782_new_19808 = glam_release!(__D_reached_19782_new_19808, glam_args)
            __active_19801_alt_19832 = glam_release!(__active_19801_alt_19832, glam_args)
            _G_stored_19860 = glam_release!(_G_stored_19860, glam_args)
            _G_stored_19873 = glam_release!(_G_stored_19873, glam_args)
            _bucket_19778 = glam_release!(_bucket_19778, glam_args)
            _delta_19766 = glam_release!(_delta_19766, glam_args)
            _start_19767 = glam_release!(_start_19767, glam_args)
        else
            _condition_19797 = glam_release!(_condition_19797, glam_args)
            _G_L_19771 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            _G_H_19774 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            (_D_bucket_19768, _G_H_19774, _G_L_19771, _delta_19766, _init_arg_19769, _init_arg_19770, _start_19767, D, ) = kernel_113baf17ffa54d9e9d8391e91f265c0d(_delta_19766, G, _D_bucket_19768, _init_arg_19769, _init_arg_19770, _start_19767, D, _G_L_19771, _G_H_19774, finch_size(G, 0), finch_size(G, 1))
            _D_reached_19790 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_19769[]) * Int(_init_arg_19770[]))), Int(_init_arg_19770[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_19769[]) + 1)), zeros(Bool, Int(_init_arg_19769[]) * Int(_init_arg_19770[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_19769[])))
            _init_arg_19769 = glam_release!(_init_arg_19769, glam_args)
            _init_arg_19770 = glam_release!(_init_arg_19770, glam_args)
            _bucket_19786 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _remaining_19787 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _condition_19796 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_D_bucket_19768, _D_reached_19790, _G_H_19774, _G_L_19771, _bucket_19786, _condition_19796, _delta_19766, _start_19767, D, ) = kernel_b45d25b593904e92a901c8928012e232(_D_bucket_19768, _D_reached_19790, _G_H_19774, _G_L_19771, _delta_19766, _start_19767, D, _bucket_19786, _remaining_19787, _condition_19796)
            _remaining_19787 = glam_release!(_remaining_19787, glam_args)
            _init_arg_19818 = glam_size(_D_bucket_19768, 0)
            _init_arg_19819 = glam_size(_D_bucket_19768, 1)
            _D_bucket_19768 = glam_release!(_D_bucket_19768, glam_args)
            _active_19803 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_19818[]) * Int(_init_arg_19819[]))), Int(_init_arg_19819[])), Int(_init_arg_19818[])))
            _init_arg_19818 = glam_release!(_init_arg_19818, glam_args)
            _init_arg_19819 = glam_release!(_init_arg_19819, glam_args)
            __active_19803_nnz_count_19885 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
            __active_19803_nnz_count_19885 = glam_release!(__active_19803_nnz_count_19885, glam_args)
            _init_arg_19822 = glam_size(_D_reached_19790, 0)
            _init_arg_19823 = glam_size(_D_reached_19790, 1)
            _D_reached_19790 = glam_release!(_D_reached_19790, glam_args)
            __D_reached_19790_new_19816 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_19822[]) * Int(_init_arg_19823[]))), Int(_init_arg_19823[])), Int(_init_arg_19822[])))
            _init_arg_19822 = glam_release!(_init_arg_19822, glam_args)
            _init_arg_19823 = glam_release!(_init_arg_19823, glam_args)
            ___D_reached_19790_new_19816_nnz_count_19902 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
            _init_arg_19882 = glam_size(_active_19803, 0)
            _init_arg_19883 = glam_size(_active_19803, 1)
            _active_19803 = glam_release!(_active_19803, glam_args)
            __active_19803_alt_19881 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_19882[]) * Int(_init_arg_19883[]))), Int(_init_arg_19883[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_19882[]) + 1)), zeros(Bool, Int(_init_arg_19882[]) * Int(_init_arg_19883[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_19882[])))
            _init_arg_19882 = glam_release!(_init_arg_19882, glam_args)
            _init_arg_19883 = glam_release!(_init_arg_19883, glam_args)
            _init_arg_19899 = glam_size(__D_reached_19790_new_19816, 0)
            _init_arg_19900 = glam_size(__D_reached_19790_new_19816, 1)
            ___D_reached_19790_new_19816_alt_19898 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_19899[]) * Int(_init_arg_19900[]))), Int(_init_arg_19900[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_19899[]) + 1)), zeros(Bool, Int(_init_arg_19899[]) * Int(_init_arg_19900[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_19899[])))
            _init_arg_19899 = glam_release!(_init_arg_19899, glam_args)
            _init_arg_19900 = glam_release!(_init_arg_19900, glam_args)
            __G_L_19771_stored_19909 = glam_dimension_size(_G_L_19771, 1)
            __G_L_19771_stored_19922 = glam_dimension_size(_G_L_19771, 1)
            while _condition_19796[]
                _condition_19796 = glam_release!(_condition_19796, glam_args)
                _lo_19788 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_19789 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _active_19803 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                __D_bucket_19768_prev_19802 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                _changed_19817 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __active_19803_in_dense_19884 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                ___D_reached_19790_new_19816_in_dense_19901 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __active_19803_nnz_count_19885 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                (___D_reached_19790_new_19816_alt_19898, ___D_reached_19790_new_19816_in_dense_19901, __D_bucket_19768_prev_19802, __D_reached_19790_new_19816, __G_L_19771_stored_19909, __G_L_19771_stored_19922, __active_19803_alt_19881, __active_19803_in_dense_19884, _G_H_19774, _G_L_19771, _active_19803, _bucket_19786, _changed_19817, _delta_19766, _hi_19789, _lo_19788, _start_19767, D, __active_19803_nnz_count_19885, ) = kernel_8bb9e941493542e18e0683041f160558(_start_19767, _bucket_19786, _delta_19766, D, ___D_reached_19790_new_19816_alt_19898, __D_reached_19790_new_19816, __G_L_19771_stored_19909, __G_L_19771_stored_19922, __active_19803_alt_19881, _G_H_19774, _G_L_19771, _lo_19788, _hi_19789, _active_19803, __D_bucket_19768_prev_19802, _changed_19817, __active_19803_in_dense_19884, ___D_reached_19790_new_19816_in_dense_19901, __active_19803_nnz_count_19885, finch_size(D, 0), finch_size(D, 1))
                while _changed_19817[]
                    _changed_19817 = glam_release!(_changed_19817, glam_args)
                    ___D_reached_19790_new_19816_in_dense_19901 = glam_release!(___D_reached_19790_new_19816_in_dense_19901, glam_args)
                    if __active_19803_in_dense_19884[]
                        __active_19803_in_dense_19884 = glam_release!(__active_19803_in_dense_19884, glam_args)
                        ___D_reached_19790_new_19816_size_19904 = glam_size(__D_reached_19790_new_19816, 0)
                        ___D_reached_19790_new_19816_size_19905 = glam_size(__D_reached_19790_new_19816, 1)
                        __active_19803_stored_19906 = glam_nnz(_active_19803, __active_19803_nnz_count_19885, 0)
                        __active_19803_stored_19907 = glam_nnz(_active_19803, __active_19803_nnz_count_19885, 1)
                        __G_L_19771_size_19908 = glam_size(_G_L_19771, 0)
                        ___D_reached_19790_new_19816_est_19910 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        ___D_reached_19790_new_19816_use_dense_19903 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___D_reached_19790_new_19816_alt_19898, ___D_reached_19790_new_19816_use_dense_19903, __D_bucket_19768_prev_19802, __D_reached_19790_new_19816, __G_L_19771_stored_19909, __G_L_19771_stored_19922, __active_19803_alt_19881, _G_H_19774, _G_L_19771, _active_19803, _bucket_19786, _delta_19766, _hi_19789, _lo_19788, _start_19767, D, ) = kernel_a8f2cbe2c4e84c0a81602de3df47d0a2(__active_19803_stored_19906, __active_19803_stored_19907, __G_L_19771_size_19908, __G_L_19771_stored_19909, ___D_reached_19790_new_19816_size_19904, ___D_reached_19790_new_19816_size_19905, ___D_reached_19790_new_19816_alt_19898, __D_bucket_19768_prev_19802, __D_reached_19790_new_19816, __G_L_19771_stored_19922, __active_19803_alt_19881, _G_H_19774, _G_L_19771, _active_19803, _bucket_19786, _delta_19766, _hi_19789, _lo_19788, _start_19767, D, ___D_reached_19790_new_19816_est_19910, ___D_reached_19790_new_19816_use_dense_19903)
                        ___D_reached_19790_new_19816_est_19910 = glam_release!(___D_reached_19790_new_19816_est_19910, glam_args)
                        ___D_reached_19790_new_19816_size_19904 = glam_release!(___D_reached_19790_new_19816_size_19904, glam_args)
                        ___D_reached_19790_new_19816_size_19905 = glam_release!(___D_reached_19790_new_19816_size_19905, glam_args)
                        __G_L_19771_size_19908 = glam_release!(__G_L_19771_size_19908, glam_args)
                        __active_19803_stored_19906 = glam_release!(__active_19803_stored_19906, glam_args)
                        __active_19803_stored_19907 = glam_release!(__active_19803_stored_19907, glam_args)
                        if ___D_reached_19790_new_19816_use_dense_19903[]
                            ___D_reached_19790_new_19816_nnz_count_19902 = glam_release!(___D_reached_19790_new_19816_nnz_count_19902, glam_args)
                            __D_reached_19790_new_19816 = glam_release!(__D_reached_19790_new_19816, glam_args)
                            __D_reached_19790_new_19816 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_active_19803, 0), finch_size(_G_L_19771, 1), ))
                            ___D_reached_19790_new_19816_nnz_count_19902 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            (___D_reached_19790_new_19816_alt_19898, __D_bucket_19768_prev_19802, __D_reached_19790_new_19816, __G_L_19771_stored_19909, __G_L_19771_stored_19922, __active_19803_alt_19881, _G_H_19774, _G_L_19771, _active_19803, _bucket_19786, _delta_19766, _hi_19789, _lo_19788, _start_19767, D, ___D_reached_19790_new_19816_nnz_count_19902, ) = kernel_7395d21b99624fbeb39a1545afa50dec(_active_19803, _G_L_19771, ___D_reached_19790_new_19816_alt_19898, __D_bucket_19768_prev_19802, __G_L_19771_stored_19909, __G_L_19771_stored_19922, __active_19803_alt_19881, _G_H_19774, _bucket_19786, _delta_19766, _hi_19789, _lo_19788, _start_19767, D, __D_reached_19790_new_19816, ___D_reached_19790_new_19816_nnz_count_19902, finch_size(_active_19803, 0), finch_size(_active_19803, 1), finch_size(_G_L_19771, 1))
                            ___D_reached_19790_new_19816_use_dense_19903 = glam_release!(___D_reached_19790_new_19816_use_dense_19903, glam_args)
                            ___D_reached_19790_new_19816_stored_19911 = glam_nnz(__D_reached_19790_new_19816, ___D_reached_19790_new_19816_nnz_count_19902, 0)
                            ___D_reached_19790_new_19816_stored_19912 = glam_nnz(__D_reached_19790_new_19816, ___D_reached_19790_new_19816_nnz_count_19902, 1)
                            ___D_reached_19790_new_19816_size_19913 = glam_size(__D_reached_19790_new_19816, 0)
                            ___D_reached_19790_new_19816_size_19914 = glam_size(__D_reached_19790_new_19816, 1)
                            ___D_reached_19790_new_19816_use_dense_19903 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            ___D_reached_19790_new_19816_to_sparse_19915 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (___D_reached_19790_new_19816_alt_19898, ___D_reached_19790_new_19816_to_sparse_19915, ___D_reached_19790_new_19816_use_dense_19903, __D_bucket_19768_prev_19802, __D_reached_19790_new_19816, __G_L_19771_stored_19909, __G_L_19771_stored_19922, __active_19803_alt_19881, _G_H_19774, _G_L_19771, _active_19803, _bucket_19786, _delta_19766, _hi_19789, _lo_19788, _start_19767, D, ) = kernel_6e094b2ce6324c40b796cf7190f41437(___D_reached_19790_new_19816_stored_19911, ___D_reached_19790_new_19816_stored_19912, ___D_reached_19790_new_19816_size_19913, ___D_reached_19790_new_19816_size_19914, ___D_reached_19790_new_19816_alt_19898, __D_bucket_19768_prev_19802, __D_reached_19790_new_19816, __G_L_19771_stored_19909, __G_L_19771_stored_19922, __active_19803_alt_19881, _G_H_19774, _G_L_19771, _active_19803, _bucket_19786, _delta_19766, _hi_19789, _lo_19788, _start_19767, D, ___D_reached_19790_new_19816_use_dense_19903, ___D_reached_19790_new_19816_to_sparse_19915)
                            ___D_reached_19790_new_19816_size_19913 = glam_release!(___D_reached_19790_new_19816_size_19913, glam_args)
                            ___D_reached_19790_new_19816_size_19914 = glam_release!(___D_reached_19790_new_19816_size_19914, glam_args)
                            ___D_reached_19790_new_19816_stored_19911 = glam_release!(___D_reached_19790_new_19816_stored_19911, glam_args)
                            ___D_reached_19790_new_19816_stored_19912 = glam_release!(___D_reached_19790_new_19816_stored_19912, glam_args)
                            if ___D_reached_19790_new_19816_to_sparse_19915[]
                                ___D_reached_19790_new_19816_to_sparse_19915 = glam_release!(___D_reached_19790_new_19816_to_sparse_19915, glam_args)
                                ___D_reached_19790_new_19816_alt_19898 = glam_release!(___D_reached_19790_new_19816_alt_19898, glam_args)
                                ___D_reached_19790_new_19816_alt_19898 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_reached_19790_new_19816, 0), finch_size(__D_reached_19790_new_19816, 1), ))
                                (___D_reached_19790_new_19816_alt_19898, ___D_reached_19790_new_19816_use_dense_19903, __D_bucket_19768_prev_19802, __D_reached_19790_new_19816, __G_L_19771_stored_19909, __G_L_19771_stored_19922, __active_19803_alt_19881, _G_H_19774, _G_L_19771, _active_19803, _bucket_19786, _delta_19766, _hi_19789, _lo_19788, _start_19767, D, ) = kernel_a3d5432fe7d44203a0f5a4a527a28d11(__D_reached_19790_new_19816, ___D_reached_19790_new_19816_use_dense_19903, __D_bucket_19768_prev_19802, __G_L_19771_stored_19909, __G_L_19771_stored_19922, __active_19803_alt_19881, _G_H_19774, _G_L_19771, _active_19803, _bucket_19786, _delta_19766, _hi_19789, _lo_19788, _start_19767, D, ___D_reached_19790_new_19816_alt_19898, finch_size(__D_reached_19790_new_19816, 0), finch_size(__D_reached_19790_new_19816, 1))
                            else
                                ___D_reached_19790_new_19816_to_sparse_19915 = glam_release!(___D_reached_19790_new_19816_to_sparse_19915, glam_args)
                            end
                        else
                            ___D_reached_19790_new_19816_alt_19898 = glam_release!(___D_reached_19790_new_19816_alt_19898, glam_args)
                            ___D_reached_19790_new_19816_alt_19898 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_19803, 0), finch_size(_G_L_19771, 1), ))
                            (___D_reached_19790_new_19816_alt_19898, ___D_reached_19790_new_19816_use_dense_19903, __D_bucket_19768_prev_19802, __D_reached_19790_new_19816, __G_L_19771_stored_19909, __G_L_19771_stored_19922, __active_19803_alt_19881, _G_H_19774, _G_L_19771, _active_19803, _bucket_19786, _delta_19766, _hi_19789, _lo_19788, _start_19767, D, ) = kernel_16d36156f3a14a7a8c249fd4f2bc86d9(_active_19803, _G_L_19771, ___D_reached_19790_new_19816_use_dense_19903, __D_bucket_19768_prev_19802, __D_reached_19790_new_19816, __G_L_19771_stored_19909, __G_L_19771_stored_19922, __active_19803_alt_19881, _G_H_19774, _bucket_19786, _delta_19766, _hi_19789, _lo_19788, _start_19767, D, ___D_reached_19790_new_19816_alt_19898, finch_size(_active_19803, 0), finch_size(_active_19803, 1), finch_size(_G_L_19771, 1))
                        end
                        ___D_reached_19790_new_19816_in_dense_19901 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___D_reached_19790_new_19816_alt_19898, ___D_reached_19790_new_19816_in_dense_19901, __D_bucket_19768_prev_19802, __D_reached_19790_new_19816, __G_L_19771_stored_19909, __G_L_19771_stored_19922, __active_19803_alt_19881, _G_H_19774, _G_L_19771, _active_19803, _bucket_19786, _delta_19766, _hi_19789, _lo_19788, _start_19767, D, ) = kernel_23f869686dfe4dfa9d44d97e5a588e48(___D_reached_19790_new_19816_use_dense_19903, ___D_reached_19790_new_19816_alt_19898, __D_bucket_19768_prev_19802, __D_reached_19790_new_19816, __G_L_19771_stored_19909, __G_L_19771_stored_19922, __active_19803_alt_19881, _G_H_19774, _G_L_19771, _active_19803, _bucket_19786, _delta_19766, _hi_19789, _lo_19788, _start_19767, D, ___D_reached_19790_new_19816_in_dense_19901)
                        ___D_reached_19790_new_19816_use_dense_19903 = glam_release!(___D_reached_19790_new_19816_use_dense_19903, glam_args)
                    else
                        __active_19803_in_dense_19884 = glam_release!(__active_19803_in_dense_19884, glam_args)
                        ___D_reached_19790_new_19816_size_19917 = glam_size(__D_reached_19790_new_19816, 0)
                        ___D_reached_19790_new_19816_size_19918 = glam_size(__D_reached_19790_new_19816, 1)
                        ___active_19803_alt_19881_size_19919 = glam_size(__active_19803_alt_19881, 0)
                        ___active_19803_alt_19881_stored_19920 = glam_dimension_size(__active_19803_alt_19881, 1)
                        __G_L_19771_size_19921 = glam_size(_G_L_19771, 0)
                        ___D_reached_19790_new_19816_est_19923 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        ___D_reached_19790_new_19816_use_dense_19916 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___D_reached_19790_new_19816_alt_19898, ___D_reached_19790_new_19816_use_dense_19916, __D_bucket_19768_prev_19802, __D_reached_19790_new_19816, __G_L_19771_stored_19909, __G_L_19771_stored_19922, __active_19803_alt_19881, _G_H_19774, _G_L_19771, _active_19803, _bucket_19786, _delta_19766, _hi_19789, _lo_19788, _start_19767, D, ) = kernel_b8818511bb8b4876bf2eb978f42fcd1c(___active_19803_alt_19881_size_19919, ___active_19803_alt_19881_stored_19920, __G_L_19771_size_19921, __G_L_19771_stored_19922, ___D_reached_19790_new_19816_size_19917, ___D_reached_19790_new_19816_size_19918, ___D_reached_19790_new_19816_alt_19898, __D_bucket_19768_prev_19802, __D_reached_19790_new_19816, __G_L_19771_stored_19909, __active_19803_alt_19881, _G_H_19774, _G_L_19771, _active_19803, _bucket_19786, _delta_19766, _hi_19789, _lo_19788, _start_19767, D, ___D_reached_19790_new_19816_est_19923, ___D_reached_19790_new_19816_use_dense_19916)
                        ___D_reached_19790_new_19816_est_19923 = glam_release!(___D_reached_19790_new_19816_est_19923, glam_args)
                        ___D_reached_19790_new_19816_size_19917 = glam_release!(___D_reached_19790_new_19816_size_19917, glam_args)
                        ___D_reached_19790_new_19816_size_19918 = glam_release!(___D_reached_19790_new_19816_size_19918, glam_args)
                        ___active_19803_alt_19881_size_19919 = glam_release!(___active_19803_alt_19881_size_19919, glam_args)
                        ___active_19803_alt_19881_stored_19920 = glam_release!(___active_19803_alt_19881_stored_19920, glam_args)
                        __G_L_19771_size_19921 = glam_release!(__G_L_19771_size_19921, glam_args)
                        if ___D_reached_19790_new_19816_use_dense_19916[]
                            ___D_reached_19790_new_19816_nnz_count_19902 = glam_release!(___D_reached_19790_new_19816_nnz_count_19902, glam_args)
                            __D_reached_19790_new_19816 = glam_release!(__D_reached_19790_new_19816, glam_args)
                            __D_reached_19790_new_19816 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_19803_alt_19881, 0), finch_size(_G_L_19771, 1), ))
                            ___D_reached_19790_new_19816_nnz_count_19902 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            (___D_reached_19790_new_19816_alt_19898, __D_bucket_19768_prev_19802, __D_reached_19790_new_19816, __G_L_19771_stored_19909, __G_L_19771_stored_19922, __active_19803_alt_19881, _G_H_19774, _G_L_19771, _active_19803, _bucket_19786, _delta_19766, _hi_19789, _lo_19788, _start_19767, D, ___D_reached_19790_new_19816_nnz_count_19902, ) = kernel_76f63c52df8e44a9bdacac3fde3efdd0(__active_19803_alt_19881, _G_L_19771, ___D_reached_19790_new_19816_alt_19898, __D_bucket_19768_prev_19802, __G_L_19771_stored_19909, __G_L_19771_stored_19922, _G_H_19774, _active_19803, _bucket_19786, _delta_19766, _hi_19789, _lo_19788, _start_19767, D, __D_reached_19790_new_19816, ___D_reached_19790_new_19816_nnz_count_19902, finch_size(__active_19803_alt_19881, 0), finch_size(__active_19803_alt_19881, 1), finch_size(_G_L_19771, 1))
                            ___D_reached_19790_new_19816_use_dense_19916 = glam_release!(___D_reached_19790_new_19816_use_dense_19916, glam_args)
                            ___D_reached_19790_new_19816_stored_19924 = glam_nnz(__D_reached_19790_new_19816, ___D_reached_19790_new_19816_nnz_count_19902, 0)
                            ___D_reached_19790_new_19816_stored_19925 = glam_nnz(__D_reached_19790_new_19816, ___D_reached_19790_new_19816_nnz_count_19902, 1)
                            ___D_reached_19790_new_19816_size_19926 = glam_size(__D_reached_19790_new_19816, 0)
                            ___D_reached_19790_new_19816_size_19927 = glam_size(__D_reached_19790_new_19816, 1)
                            ___D_reached_19790_new_19816_use_dense_19916 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            ___D_reached_19790_new_19816_to_sparse_19928 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (___D_reached_19790_new_19816_alt_19898, ___D_reached_19790_new_19816_to_sparse_19928, ___D_reached_19790_new_19816_use_dense_19916, __D_bucket_19768_prev_19802, __D_reached_19790_new_19816, __G_L_19771_stored_19909, __G_L_19771_stored_19922, __active_19803_alt_19881, _G_H_19774, _G_L_19771, _active_19803, _bucket_19786, _delta_19766, _hi_19789, _lo_19788, _start_19767, D, ) = kernel_6e094b2ce6324c40b796cf7190f41437(___D_reached_19790_new_19816_stored_19924, ___D_reached_19790_new_19816_stored_19925, ___D_reached_19790_new_19816_size_19926, ___D_reached_19790_new_19816_size_19927, ___D_reached_19790_new_19816_alt_19898, __D_bucket_19768_prev_19802, __D_reached_19790_new_19816, __G_L_19771_stored_19909, __G_L_19771_stored_19922, __active_19803_alt_19881, _G_H_19774, _G_L_19771, _active_19803, _bucket_19786, _delta_19766, _hi_19789, _lo_19788, _start_19767, D, ___D_reached_19790_new_19816_use_dense_19916, ___D_reached_19790_new_19816_to_sparse_19928)
                            ___D_reached_19790_new_19816_size_19926 = glam_release!(___D_reached_19790_new_19816_size_19926, glam_args)
                            ___D_reached_19790_new_19816_size_19927 = glam_release!(___D_reached_19790_new_19816_size_19927, glam_args)
                            ___D_reached_19790_new_19816_stored_19924 = glam_release!(___D_reached_19790_new_19816_stored_19924, glam_args)
                            ___D_reached_19790_new_19816_stored_19925 = glam_release!(___D_reached_19790_new_19816_stored_19925, glam_args)
                            if ___D_reached_19790_new_19816_to_sparse_19928[]
                                ___D_reached_19790_new_19816_to_sparse_19928 = glam_release!(___D_reached_19790_new_19816_to_sparse_19928, glam_args)
                                ___D_reached_19790_new_19816_alt_19898 = glam_release!(___D_reached_19790_new_19816_alt_19898, glam_args)
                                ___D_reached_19790_new_19816_alt_19898 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_reached_19790_new_19816, 0), finch_size(__D_reached_19790_new_19816, 1), ))
                                (___D_reached_19790_new_19816_alt_19898, ___D_reached_19790_new_19816_use_dense_19916, __D_bucket_19768_prev_19802, __D_reached_19790_new_19816, __G_L_19771_stored_19909, __G_L_19771_stored_19922, __active_19803_alt_19881, _G_H_19774, _G_L_19771, _active_19803, _bucket_19786, _delta_19766, _hi_19789, _lo_19788, _start_19767, D, ) = kernel_a3d5432fe7d44203a0f5a4a527a28d11(__D_reached_19790_new_19816, ___D_reached_19790_new_19816_use_dense_19916, __D_bucket_19768_prev_19802, __G_L_19771_stored_19909, __G_L_19771_stored_19922, __active_19803_alt_19881, _G_H_19774, _G_L_19771, _active_19803, _bucket_19786, _delta_19766, _hi_19789, _lo_19788, _start_19767, D, ___D_reached_19790_new_19816_alt_19898, finch_size(__D_reached_19790_new_19816, 0), finch_size(__D_reached_19790_new_19816, 1))
                            else
                                ___D_reached_19790_new_19816_to_sparse_19928 = glam_release!(___D_reached_19790_new_19816_to_sparse_19928, glam_args)
                            end
                        else
                            ___D_reached_19790_new_19816_alt_19898 = glam_release!(___D_reached_19790_new_19816_alt_19898, glam_args)
                            ___D_reached_19790_new_19816_alt_19898 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__active_19803_alt_19881, 0), finch_size(_G_L_19771, 1), ))
                            (___D_reached_19790_new_19816_alt_19898, ___D_reached_19790_new_19816_use_dense_19916, __D_bucket_19768_prev_19802, __D_reached_19790_new_19816, __G_L_19771_stored_19909, __G_L_19771_stored_19922, __active_19803_alt_19881, _G_H_19774, _G_L_19771, _active_19803, _bucket_19786, _delta_19766, _hi_19789, _lo_19788, _start_19767, D, ) = kernel_a4e2e0a5f194499397a9eea01eabb905(__active_19803_alt_19881, _G_L_19771, ___D_reached_19790_new_19816_use_dense_19916, __D_bucket_19768_prev_19802, __D_reached_19790_new_19816, __G_L_19771_stored_19909, __G_L_19771_stored_19922, _G_H_19774, _active_19803, _bucket_19786, _delta_19766, _hi_19789, _lo_19788, _start_19767, D, ___D_reached_19790_new_19816_alt_19898, finch_size(__active_19803_alt_19881, 0), finch_size(__active_19803_alt_19881, 1), finch_size(_G_L_19771, 1))
                        end
                        ___D_reached_19790_new_19816_in_dense_19901 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___D_reached_19790_new_19816_alt_19898, ___D_reached_19790_new_19816_in_dense_19901, __D_bucket_19768_prev_19802, __D_reached_19790_new_19816, __G_L_19771_stored_19909, __G_L_19771_stored_19922, __active_19803_alt_19881, _G_H_19774, _G_L_19771, _active_19803, _bucket_19786, _delta_19766, _hi_19789, _lo_19788, _start_19767, D, ) = kernel_23f869686dfe4dfa9d44d97e5a588e48(___D_reached_19790_new_19816_use_dense_19916, ___D_reached_19790_new_19816_alt_19898, __D_bucket_19768_prev_19802, __D_reached_19790_new_19816, __G_L_19771_stored_19909, __G_L_19771_stored_19922, __active_19803_alt_19881, _G_H_19774, _G_L_19771, _active_19803, _bucket_19786, _delta_19766, _hi_19789, _lo_19788, _start_19767, D, ___D_reached_19790_new_19816_in_dense_19901)
                        ___D_reached_19790_new_19816_use_dense_19916 = glam_release!(___D_reached_19790_new_19816_use_dense_19916, glam_args)
                    end
                    if ___D_reached_19790_new_19816_in_dense_19901[]
                        (___D_reached_19790_new_19816_alt_19898, ___D_reached_19790_new_19816_in_dense_19901, __D_bucket_19768_prev_19802, __D_reached_19790_new_19816, __G_L_19771_stored_19909, __G_L_19771_stored_19922, __active_19803_alt_19881, _G_H_19774, _G_L_19771, _active_19803, _bucket_19786, _delta_19766, _hi_19789, _lo_19788, _start_19767, D, ) = kernel_d31c7a6683814a99ae05c310a747155c(D, __D_reached_19790_new_19816, ___D_reached_19790_new_19816_alt_19898, ___D_reached_19790_new_19816_in_dense_19901, __D_bucket_19768_prev_19802, __G_L_19771_stored_19909, __G_L_19771_stored_19922, __active_19803_alt_19881, _G_H_19774, _G_L_19771, _active_19803, _bucket_19786, _delta_19766, _hi_19789, _lo_19788, _start_19767, finch_size(D, 0), finch_size(D, 1))
                        __active_19803_size_19887 = glam_size(_active_19803, 0)
                        __active_19803_size_19888 = glam_size(_active_19803, 1)
                        ___D_reached_19790_new_19816_stored_19889 = glam_nnz(__D_reached_19790_new_19816, ___D_reached_19790_new_19816_nnz_count_19902, 0)
                        ___D_reached_19790_new_19816_stored_19890 = glam_nnz(__D_reached_19790_new_19816, ___D_reached_19790_new_19816_nnz_count_19902, 1)
                        __active_19803_est_19891 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        __active_19803_use_dense_19886 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___D_reached_19790_new_19816_alt_19898, ___D_reached_19790_new_19816_in_dense_19901, __D_bucket_19768_prev_19802, __D_reached_19790_new_19816, __G_L_19771_stored_19909, __G_L_19771_stored_19922, __active_19803_alt_19881, __active_19803_use_dense_19886, _G_H_19774, _G_L_19771, _active_19803, _bucket_19786, _delta_19766, _hi_19789, _lo_19788, _start_19767, D, ) = kernel_71748935d51b4ddf832cfe95777c9210(___D_reached_19790_new_19816_stored_19889, ___D_reached_19790_new_19816_stored_19890, __active_19803_size_19887, __active_19803_size_19888, ___D_reached_19790_new_19816_alt_19898, ___D_reached_19790_new_19816_in_dense_19901, __D_bucket_19768_prev_19802, __D_reached_19790_new_19816, __G_L_19771_stored_19909, __G_L_19771_stored_19922, __active_19803_alt_19881, _G_H_19774, _G_L_19771, _active_19803, _bucket_19786, _delta_19766, _hi_19789, _lo_19788, _start_19767, D, __active_19803_est_19891, __active_19803_use_dense_19886)
                        ___D_reached_19790_new_19816_stored_19889 = glam_release!(___D_reached_19790_new_19816_stored_19889, glam_args)
                        ___D_reached_19790_new_19816_stored_19890 = glam_release!(___D_reached_19790_new_19816_stored_19890, glam_args)
                        __active_19803_est_19891 = glam_release!(__active_19803_est_19891, glam_args)
                        __active_19803_size_19887 = glam_release!(__active_19803_size_19887, glam_args)
                        __active_19803_size_19888 = glam_release!(__active_19803_size_19888, glam_args)
                        if __active_19803_use_dense_19886[]
                            __active_19803_nnz_count_19885 = glam_release!(__active_19803_nnz_count_19885, glam_args)
                            _active_19803 = glam_release!(_active_19803, glam_args)
                            _active_19803 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__D_reached_19790_new_19816, 0), finch_size(__D_reached_19790_new_19816, 1), ))
                            __active_19803_nnz_count_19885 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            (___D_reached_19790_new_19816_alt_19898, ___D_reached_19790_new_19816_in_dense_19901, __D_bucket_19768_prev_19802, __D_reached_19790_new_19816, __G_L_19771_stored_19909, __G_L_19771_stored_19922, __active_19803_alt_19881, _G_H_19774, _G_L_19771, _active_19803, _bucket_19786, _delta_19766, _hi_19789, _lo_19788, _start_19767, D, __active_19803_nnz_count_19885, ) = kernel_6e2c81e50be04b45b8a26d9b49deddb5(__D_reached_19790_new_19816, __D_bucket_19768_prev_19802, D, _lo_19788, _hi_19789, ___D_reached_19790_new_19816_alt_19898, ___D_reached_19790_new_19816_in_dense_19901, __G_L_19771_stored_19909, __G_L_19771_stored_19922, __active_19803_alt_19881, _G_H_19774, _G_L_19771, _bucket_19786, _delta_19766, _start_19767, _active_19803, __active_19803_nnz_count_19885, finch_size(__D_reached_19790_new_19816, 0), finch_size(__D_reached_19790_new_19816, 1))
                            __active_19803_use_dense_19886 = glam_release!(__active_19803_use_dense_19886, glam_args)
                            __active_19803_stored_19892 = glam_nnz(_active_19803, __active_19803_nnz_count_19885, 0)
                            __active_19803_stored_19893 = glam_nnz(_active_19803, __active_19803_nnz_count_19885, 1)
                            __active_19803_size_19894 = glam_size(_active_19803, 0)
                            __active_19803_size_19895 = glam_size(_active_19803, 1)
                            __active_19803_use_dense_19886 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            __active_19803_to_sparse_19896 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (___D_reached_19790_new_19816_alt_19898, ___D_reached_19790_new_19816_in_dense_19901, __D_bucket_19768_prev_19802, __D_reached_19790_new_19816, __G_L_19771_stored_19909, __G_L_19771_stored_19922, __active_19803_alt_19881, __active_19803_to_sparse_19896, __active_19803_use_dense_19886, _G_H_19774, _G_L_19771, _active_19803, _bucket_19786, _delta_19766, _hi_19789, _lo_19788, _start_19767, D, ) = kernel_79cb6aee81dd453eb7f8a69808dc4211(__active_19803_stored_19892, __active_19803_stored_19893, __active_19803_size_19894, __active_19803_size_19895, ___D_reached_19790_new_19816_alt_19898, ___D_reached_19790_new_19816_in_dense_19901, __D_bucket_19768_prev_19802, __D_reached_19790_new_19816, __G_L_19771_stored_19909, __G_L_19771_stored_19922, __active_19803_alt_19881, _G_H_19774, _G_L_19771, _active_19803, _bucket_19786, _delta_19766, _hi_19789, _lo_19788, _start_19767, D, __active_19803_use_dense_19886, __active_19803_to_sparse_19896)
                            __active_19803_size_19894 = glam_release!(__active_19803_size_19894, glam_args)
                            __active_19803_size_19895 = glam_release!(__active_19803_size_19895, glam_args)
                            __active_19803_stored_19892 = glam_release!(__active_19803_stored_19892, glam_args)
                            __active_19803_stored_19893 = glam_release!(__active_19803_stored_19893, glam_args)
                            if __active_19803_to_sparse_19896[]
                                __active_19803_to_sparse_19896 = glam_release!(__active_19803_to_sparse_19896, glam_args)
                                __active_19803_alt_19881 = glam_release!(__active_19803_alt_19881, glam_args)
                                __active_19803_alt_19881 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_19803, 0), finch_size(_active_19803, 1), ))
                                (___D_reached_19790_new_19816_alt_19898, ___D_reached_19790_new_19816_in_dense_19901, __D_bucket_19768_prev_19802, __D_reached_19790_new_19816, __G_L_19771_stored_19909, __G_L_19771_stored_19922, __active_19803_alt_19881, __active_19803_use_dense_19886, _G_H_19774, _G_L_19771, _active_19803, _bucket_19786, _delta_19766, _hi_19789, _lo_19788, _start_19767, D, ) = kernel_b044ee497117411d9a54dd0bdfe04a4b(_active_19803, ___D_reached_19790_new_19816_alt_19898, ___D_reached_19790_new_19816_in_dense_19901, __D_bucket_19768_prev_19802, __D_reached_19790_new_19816, __G_L_19771_stored_19909, __G_L_19771_stored_19922, __active_19803_use_dense_19886, _G_H_19774, _G_L_19771, _bucket_19786, _delta_19766, _hi_19789, _lo_19788, _start_19767, D, __active_19803_alt_19881, finch_size(_active_19803, 0), finch_size(_active_19803, 1))
                            else
                                __active_19803_to_sparse_19896 = glam_release!(__active_19803_to_sparse_19896, glam_args)
                            end
                        else
                            __active_19803_alt_19881 = glam_release!(__active_19803_alt_19881, glam_args)
                            __active_19803_alt_19881 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_reached_19790_new_19816, 0), finch_size(__D_reached_19790_new_19816, 1), ))
                            (___D_reached_19790_new_19816_alt_19898, ___D_reached_19790_new_19816_in_dense_19901, __D_bucket_19768_prev_19802, __D_reached_19790_new_19816, __G_L_19771_stored_19909, __G_L_19771_stored_19922, __active_19803_alt_19881, __active_19803_use_dense_19886, _G_H_19774, _G_L_19771, _active_19803, _bucket_19786, _delta_19766, _hi_19789, _lo_19788, _start_19767, D, ) = kernel_87343466f1694070840ae9b1bedd3c04(__D_reached_19790_new_19816, __D_bucket_19768_prev_19802, D, _lo_19788, _hi_19789, ___D_reached_19790_new_19816_alt_19898, ___D_reached_19790_new_19816_in_dense_19901, __G_L_19771_stored_19909, __G_L_19771_stored_19922, __active_19803_use_dense_19886, _G_H_19774, _G_L_19771, _active_19803, _bucket_19786, _delta_19766, _start_19767, __active_19803_alt_19881, finch_size(__D_reached_19790_new_19816, 0), finch_size(__D_reached_19790_new_19816, 1))
                        end
                    else
                        (___D_reached_19790_new_19816_alt_19898, ___D_reached_19790_new_19816_in_dense_19901, __D_bucket_19768_prev_19802, __D_reached_19790_new_19816, __G_L_19771_stored_19909, __G_L_19771_stored_19922, __active_19803_alt_19881, _G_H_19774, _G_L_19771, _active_19803, _bucket_19786, _delta_19766, _hi_19789, _lo_19788, _start_19767, D, ) = kernel_79a3f8cd3d5e401993b6a100d7416523(D, ___D_reached_19790_new_19816_alt_19898, ___D_reached_19790_new_19816_in_dense_19901, __D_bucket_19768_prev_19802, __D_reached_19790_new_19816, __G_L_19771_stored_19909, __G_L_19771_stored_19922, __active_19803_alt_19881, _G_H_19774, _G_L_19771, _active_19803, _bucket_19786, _delta_19766, _hi_19789, _lo_19788, _start_19767, finch_size(D, 0), finch_size(D, 1))
                        __active_19803_size_19887 = glam_size(_active_19803, 0)
                        __active_19803_size_19888 = glam_size(_active_19803, 1)
                        ___D_reached_19790_new_19816_stored_19889 = glam_dimension_size(___D_reached_19790_new_19816_alt_19898, 0)
                        ___D_reached_19790_new_19816_stored_19890 = glam_dimension_size(___D_reached_19790_new_19816_alt_19898, 1)
                        __active_19803_est_19891 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        __active_19803_use_dense_19886 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___D_reached_19790_new_19816_alt_19898, ___D_reached_19790_new_19816_in_dense_19901, __D_bucket_19768_prev_19802, __D_reached_19790_new_19816, __G_L_19771_stored_19909, __G_L_19771_stored_19922, __active_19803_alt_19881, __active_19803_use_dense_19886, _G_H_19774, _G_L_19771, _active_19803, _bucket_19786, _delta_19766, _hi_19789, _lo_19788, _start_19767, D, ) = kernel_71748935d51b4ddf832cfe95777c9210(___D_reached_19790_new_19816_stored_19889, ___D_reached_19790_new_19816_stored_19890, __active_19803_size_19887, __active_19803_size_19888, ___D_reached_19790_new_19816_alt_19898, ___D_reached_19790_new_19816_in_dense_19901, __D_bucket_19768_prev_19802, __D_reached_19790_new_19816, __G_L_19771_stored_19909, __G_L_19771_stored_19922, __active_19803_alt_19881, _G_H_19774, _G_L_19771, _active_19803, _bucket_19786, _delta_19766, _hi_19789, _lo_19788, _start_19767, D, __active_19803_est_19891, __active_19803_use_dense_19886)
                        ___D_reached_19790_new_19816_stored_19889 = glam_release!(___D_reached_19790_new_19816_stored_19889, glam_args)
                        ___D_reached_19790_new_19816_stored_19890 = glam_release!(___D_reached_19790_new_19816_stored_19890, glam_args)
                        __active_19803_est_19891 = glam_release!(__active_19803_est_19891, glam_args)
                        __active_19803_size_19887 = glam_release!(__active_19803_size_19887, glam_args)
                        __active_19803_size_19888 = glam_release!(__active_19803_size_19888, glam_args)
                        if __active_19803_use_dense_19886[]
                            __active_19803_nnz_count_19885 = glam_release!(__active_19803_nnz_count_19885, glam_args)
                            _active_19803 = glam_release!(_active_19803, glam_args)
                            _active_19803 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(___D_reached_19790_new_19816_alt_19898, 0), finch_size(___D_reached_19790_new_19816_alt_19898, 1), ))
                            __active_19803_nnz_count_19885 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            (___D_reached_19790_new_19816_alt_19898, ___D_reached_19790_new_19816_in_dense_19901, __D_bucket_19768_prev_19802, __D_reached_19790_new_19816, __G_L_19771_stored_19909, __G_L_19771_stored_19922, __active_19803_alt_19881, _G_H_19774, _G_L_19771, _active_19803, _bucket_19786, _delta_19766, _hi_19789, _lo_19788, _start_19767, D, __active_19803_nnz_count_19885, ) = kernel_d8f367a0cd3e4f188c7ad6e30af557cc(___D_reached_19790_new_19816_alt_19898, __D_bucket_19768_prev_19802, D, _lo_19788, _hi_19789, ___D_reached_19790_new_19816_in_dense_19901, __D_reached_19790_new_19816, __G_L_19771_stored_19909, __G_L_19771_stored_19922, __active_19803_alt_19881, _G_H_19774, _G_L_19771, _bucket_19786, _delta_19766, _start_19767, _active_19803, __active_19803_nnz_count_19885, finch_size(___D_reached_19790_new_19816_alt_19898, 0), finch_size(___D_reached_19790_new_19816_alt_19898, 1))
                            __active_19803_use_dense_19886 = glam_release!(__active_19803_use_dense_19886, glam_args)
                            __active_19803_stored_19892 = glam_nnz(_active_19803, __active_19803_nnz_count_19885, 0)
                            __active_19803_stored_19893 = glam_nnz(_active_19803, __active_19803_nnz_count_19885, 1)
                            __active_19803_size_19894 = glam_size(_active_19803, 0)
                            __active_19803_size_19895 = glam_size(_active_19803, 1)
                            __active_19803_use_dense_19886 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            __active_19803_to_sparse_19896 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (___D_reached_19790_new_19816_alt_19898, ___D_reached_19790_new_19816_in_dense_19901, __D_bucket_19768_prev_19802, __D_reached_19790_new_19816, __G_L_19771_stored_19909, __G_L_19771_stored_19922, __active_19803_alt_19881, __active_19803_to_sparse_19896, __active_19803_use_dense_19886, _G_H_19774, _G_L_19771, _active_19803, _bucket_19786, _delta_19766, _hi_19789, _lo_19788, _start_19767, D, ) = kernel_79cb6aee81dd453eb7f8a69808dc4211(__active_19803_stored_19892, __active_19803_stored_19893, __active_19803_size_19894, __active_19803_size_19895, ___D_reached_19790_new_19816_alt_19898, ___D_reached_19790_new_19816_in_dense_19901, __D_bucket_19768_prev_19802, __D_reached_19790_new_19816, __G_L_19771_stored_19909, __G_L_19771_stored_19922, __active_19803_alt_19881, _G_H_19774, _G_L_19771, _active_19803, _bucket_19786, _delta_19766, _hi_19789, _lo_19788, _start_19767, D, __active_19803_use_dense_19886, __active_19803_to_sparse_19896)
                            __active_19803_size_19894 = glam_release!(__active_19803_size_19894, glam_args)
                            __active_19803_size_19895 = glam_release!(__active_19803_size_19895, glam_args)
                            __active_19803_stored_19892 = glam_release!(__active_19803_stored_19892, glam_args)
                            __active_19803_stored_19893 = glam_release!(__active_19803_stored_19893, glam_args)
                            if __active_19803_to_sparse_19896[]
                                __active_19803_to_sparse_19896 = glam_release!(__active_19803_to_sparse_19896, glam_args)
                                __active_19803_alt_19881 = glam_release!(__active_19803_alt_19881, glam_args)
                                __active_19803_alt_19881 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_19803, 0), finch_size(_active_19803, 1), ))
                                (___D_reached_19790_new_19816_alt_19898, ___D_reached_19790_new_19816_in_dense_19901, __D_bucket_19768_prev_19802, __D_reached_19790_new_19816, __G_L_19771_stored_19909, __G_L_19771_stored_19922, __active_19803_alt_19881, __active_19803_use_dense_19886, _G_H_19774, _G_L_19771, _active_19803, _bucket_19786, _delta_19766, _hi_19789, _lo_19788, _start_19767, D, ) = kernel_b044ee497117411d9a54dd0bdfe04a4b(_active_19803, ___D_reached_19790_new_19816_alt_19898, ___D_reached_19790_new_19816_in_dense_19901, __D_bucket_19768_prev_19802, __D_reached_19790_new_19816, __G_L_19771_stored_19909, __G_L_19771_stored_19922, __active_19803_use_dense_19886, _G_H_19774, _G_L_19771, _bucket_19786, _delta_19766, _hi_19789, _lo_19788, _start_19767, D, __active_19803_alt_19881, finch_size(_active_19803, 0), finch_size(_active_19803, 1))
                            else
                                __active_19803_to_sparse_19896 = glam_release!(__active_19803_to_sparse_19896, glam_args)
                            end
                        else
                            __active_19803_alt_19881 = glam_release!(__active_19803_alt_19881, glam_args)
                            __active_19803_alt_19881 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(___D_reached_19790_new_19816_alt_19898, 0), finch_size(___D_reached_19790_new_19816_alt_19898, 1), ))
                            (___D_reached_19790_new_19816_alt_19898, ___D_reached_19790_new_19816_in_dense_19901, __D_bucket_19768_prev_19802, __D_reached_19790_new_19816, __G_L_19771_stored_19909, __G_L_19771_stored_19922, __active_19803_alt_19881, __active_19803_use_dense_19886, _G_H_19774, _G_L_19771, _active_19803, _bucket_19786, _delta_19766, _hi_19789, _lo_19788, _start_19767, D, ) = kernel_c8a9b90e584c47d0aa8a771eaca590d0(___D_reached_19790_new_19816_alt_19898, __D_bucket_19768_prev_19802, D, _lo_19788, _hi_19789, ___D_reached_19790_new_19816_in_dense_19901, __D_reached_19790_new_19816, __G_L_19771_stored_19909, __G_L_19771_stored_19922, __active_19803_use_dense_19886, _G_H_19774, _G_L_19771, _active_19803, _bucket_19786, _delta_19766, _start_19767, __active_19803_alt_19881, finch_size(___D_reached_19790_new_19816_alt_19898, 0), finch_size(___D_reached_19790_new_19816_alt_19898, 1))
                        end
                    end
                    __active_19803_in_dense_19884 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (___D_reached_19790_new_19816_alt_19898, ___D_reached_19790_new_19816_in_dense_19901, __D_bucket_19768_prev_19802, __D_reached_19790_new_19816, __G_L_19771_stored_19909, __G_L_19771_stored_19922, __active_19803_alt_19881, __active_19803_in_dense_19884, __active_19803_use_dense_19886, _G_H_19774, _G_L_19771, _active_19803, _bucket_19786, _delta_19766, _hi_19789, _lo_19788, _start_19767, D, ) = kernel_a31a7cf89d6b46af97b6b4e5ea13849f(__active_19803_use_dense_19886, ___D_reached_19790_new_19816_alt_19898, ___D_reached_19790_new_19816_in_dense_19901, __D_bucket_19768_prev_19802, __D_reached_19790_new_19816, __G_L_19771_stored_19909, __G_L_19771_stored_19922, __active_19803_alt_19881, _G_H_19774, _G_L_19771, _active_19803, _bucket_19786, _delta_19766, _hi_19789, _lo_19788, _start_19767, D, __active_19803_in_dense_19884)
                    if __active_19803_use_dense_19886[]
                        __active_19803_use_dense_19886 = glam_release!(__active_19803_use_dense_19886, glam_args)
                        _changed_19817 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___D_reached_19790_new_19816_alt_19898, ___D_reached_19790_new_19816_in_dense_19901, __D_bucket_19768_prev_19802, __D_reached_19790_new_19816, __G_L_19771_stored_19909, __G_L_19771_stored_19922, __active_19803_alt_19881, __active_19803_in_dense_19884, _G_H_19774, _G_L_19771, _active_19803, _bucket_19786, _changed_19817, _delta_19766, _hi_19789, _lo_19788, _start_19767, D, ) = kernel_b4efdc07ec1443208a19bf112e11bbdf(_active_19803, D, _lo_19788, _hi_19789, __D_bucket_19768_prev_19802, ___D_reached_19790_new_19816_alt_19898, ___D_reached_19790_new_19816_in_dense_19901, __D_reached_19790_new_19816, __G_L_19771_stored_19909, __G_L_19771_stored_19922, __active_19803_alt_19881, __active_19803_in_dense_19884, _G_H_19774, _G_L_19771, _bucket_19786, _delta_19766, _start_19767, _changed_19817, finch_size(_active_19803, 0), finch_size(_active_19803, 1))
                    else
                        __active_19803_use_dense_19886 = glam_release!(__active_19803_use_dense_19886, glam_args)
                        _changed_19817 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___D_reached_19790_new_19816_alt_19898, ___D_reached_19790_new_19816_in_dense_19901, __D_bucket_19768_prev_19802, __D_reached_19790_new_19816, __G_L_19771_stored_19909, __G_L_19771_stored_19922, __active_19803_alt_19881, __active_19803_in_dense_19884, _G_H_19774, _G_L_19771, _active_19803, _bucket_19786, _changed_19817, _delta_19766, _hi_19789, _lo_19788, _start_19767, D, ) = kernel_1eca22c22f304399a43d33fe3db5c7da(__active_19803_alt_19881, D, _lo_19788, _hi_19789, __D_bucket_19768_prev_19802, ___D_reached_19790_new_19816_alt_19898, ___D_reached_19790_new_19816_in_dense_19901, __D_reached_19790_new_19816, __G_L_19771_stored_19909, __G_L_19771_stored_19922, __active_19803_in_dense_19884, _G_H_19774, _G_L_19771, _active_19803, _bucket_19786, _delta_19766, _start_19767, _changed_19817, finch_size(__active_19803_alt_19881, 0), finch_size(__active_19803_alt_19881, 1))
                    end
                end
                _changed_19817 = glam_release!(_changed_19817, glam_args)
                __active_19803_in_alt_19897 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (___D_reached_19790_new_19816_alt_19898, ___D_reached_19790_new_19816_in_dense_19901, __D_reached_19790_new_19816, __G_L_19771_stored_19909, __G_L_19771_stored_19922, __active_19803_alt_19881, __active_19803_in_alt_19897, _G_H_19774, _G_L_19771, _bucket_19786, _delta_19766, _hi_19789, _lo_19788, _start_19767, D, ) = kernel_539776dbc35343169ad06421611da4c9(__active_19803_in_dense_19884, ___D_reached_19790_new_19816_alt_19898, ___D_reached_19790_new_19816_in_dense_19901, __D_reached_19790_new_19816, __G_L_19771_stored_19909, __G_L_19771_stored_19922, __active_19803_alt_19881, _G_H_19774, _G_L_19771, _bucket_19786, _delta_19766, _hi_19789, _lo_19788, _start_19767, D, __active_19803_in_alt_19897)
                __D_bucket_19768_prev_19802 = glam_release!(__D_bucket_19768_prev_19802, glam_args)
                __active_19803_in_dense_19884 = glam_release!(__active_19803_in_dense_19884, glam_args)
                __active_19803_nnz_count_19885 = glam_release!(__active_19803_nnz_count_19885, glam_args)
                _active_19803 = glam_release!(_active_19803, glam_args)
                if __active_19803_in_alt_19897[]
                    __active_19803_in_alt_19897 = glam_release!(__active_19803_in_alt_19897, glam_args)
                else
                    __active_19803_in_alt_19897 = glam_release!(__active_19803_in_alt_19897, glam_args)
                end
                ___D_reached_19790_new_19816_in_alt_19929 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (___D_reached_19790_new_19816_alt_19898, ___D_reached_19790_new_19816_in_alt_19929, __D_reached_19790_new_19816, __G_L_19771_stored_19909, __G_L_19771_stored_19922, __active_19803_alt_19881, _G_H_19774, _G_L_19771, _bucket_19786, _delta_19766, _hi_19789, _lo_19788, _start_19767, D, ) = kernel_b464a34587b54ac99f9a26de34f0abc8(___D_reached_19790_new_19816_in_dense_19901, ___D_reached_19790_new_19816_alt_19898, __D_reached_19790_new_19816, __G_L_19771_stored_19909, __G_L_19771_stored_19922, __active_19803_alt_19881, _G_H_19774, _G_L_19771, _bucket_19786, _delta_19766, _hi_19789, _lo_19788, _start_19767, D, ___D_reached_19790_new_19816_in_alt_19929)
                ___D_reached_19790_new_19816_in_dense_19901 = glam_release!(___D_reached_19790_new_19816_in_dense_19901, glam_args)
                if ___D_reached_19790_new_19816_in_alt_19929[]
                    ___D_reached_19790_new_19816_in_alt_19929 = glam_release!(___D_reached_19790_new_19816_in_alt_19929, glam_args)
                    ___D_reached_19790_new_19816_nnz_count_19902 = glam_release!(___D_reached_19790_new_19816_nnz_count_19902, glam_args)
                    __D_reached_19790_new_19816 = glam_release!(__D_reached_19790_new_19816, glam_args)
                    __D_reached_19790_new_19816 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(___D_reached_19790_new_19816_alt_19898, 0), finch_size(___D_reached_19790_new_19816_alt_19898, 1), ))
                    ___D_reached_19790_new_19816_nnz_count_19902 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    (___D_reached_19790_new_19816_alt_19898, __D_reached_19790_new_19816, __G_L_19771_stored_19909, __G_L_19771_stored_19922, __active_19803_alt_19881, _G_H_19774, _G_L_19771, _bucket_19786, _delta_19766, _hi_19789, _lo_19788, _start_19767, D, ___D_reached_19790_new_19816_nnz_count_19902, ) = kernel_29da1e4f2d6f4198b0ee422fb108de01(___D_reached_19790_new_19816_alt_19898, __G_L_19771_stored_19909, __G_L_19771_stored_19922, __active_19803_alt_19881, _G_H_19774, _G_L_19771, _bucket_19786, _delta_19766, _hi_19789, _lo_19788, _start_19767, D, __D_reached_19790_new_19816, ___D_reached_19790_new_19816_nnz_count_19902, finch_size(___D_reached_19790_new_19816_alt_19898, 0), finch_size(___D_reached_19790_new_19816_alt_19898, 1))
                else
                    ___D_reached_19790_new_19816_in_alt_19929 = glam_release!(___D_reached_19790_new_19816_in_alt_19929, glam_args)
                end
                _D_bucket_19768 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                _D_reached_heavy_19793 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), finch_size(D, 1), ))
                _remaining_19787 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _condition_19796 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (___D_reached_19790_new_19816_alt_19898, __D_reached_19790_new_19816, __G_L_19771_stored_19909, __G_L_19771_stored_19922, __active_19803_alt_19881, _G_H_19774, _G_L_19771, _bucket_19786, _condition_19796, _delta_19766, _start_19767, D, ) = kernel_ddcf97da0801463db70232ad2d3f48ff(D, _lo_19788, _hi_19789, _G_H_19774, _bucket_19786, _start_19767, _delta_19766, ___D_reached_19790_new_19816_alt_19898, __D_reached_19790_new_19816, __G_L_19771_stored_19909, __G_L_19771_stored_19922, __active_19803_alt_19881, _G_L_19771, _D_bucket_19768, _D_reached_heavy_19793, _remaining_19787, _condition_19796, finch_size(D, 0), finch_size(D, 1))
                _D_bucket_19768 = glam_release!(_D_bucket_19768, glam_args)
                _D_reached_heavy_19793 = glam_release!(_D_reached_heavy_19793, glam_args)
                _hi_19789 = glam_release!(_hi_19789, glam_args)
                _lo_19788 = glam_release!(_lo_19788, glam_args)
                _remaining_19787 = glam_release!(_remaining_19787, glam_args)
            end
            _condition_19796 = glam_release!(_condition_19796, glam_args)
            ___D_reached_19790_new_19816_alt_19898 = glam_release!(___D_reached_19790_new_19816_alt_19898, glam_args)
            ___D_reached_19790_new_19816_nnz_count_19902 = glam_release!(___D_reached_19790_new_19816_nnz_count_19902, glam_args)
            __D_reached_19790_new_19816 = glam_release!(__D_reached_19790_new_19816, glam_args)
            __G_L_19771_stored_19909 = glam_release!(__G_L_19771_stored_19909, glam_args)
            __G_L_19771_stored_19922 = glam_release!(__G_L_19771_stored_19922, glam_args)
            __active_19803_alt_19881 = glam_release!(__active_19803_alt_19881, glam_args)
            _G_H_19774 = glam_release!(_G_H_19774, glam_args)
            _G_L_19771 = glam_release!(_G_L_19771, glam_args)
            _bucket_19786 = glam_release!(_bucket_19786, glam_args)
            _delta_19766 = glam_release!(_delta_19766, glam_args)
            _start_19767 = glam_release!(_start_19767, glam_args)
        end
    else
        _condition_19799 = glam_release!(_condition_19799, glam_args)
        _active_19807 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
        _D_prev_19806 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
        __active_19807_nnz_count_19934 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
        (_D_prev_19806, _active_19807, D, D_new, G, __active_19807_nnz_count_19934, ) = kernel_3a66678059454d34a2379a2864952fdc(D, D_new, G, _active_19807, _D_prev_19806, __active_19807_nnz_count_19934, finch_size(D, 0), finch_size(D, 1))
        _init_arg_19830 = glam_size(D_new, 0)
        _init_arg_19831 = glam_size(D_new, 1)
        D_new = glam_release!(D_new, glam_args)
        _D_new_new_19824 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_19830[]) * Int(_init_arg_19831[]))), Int(_init_arg_19831[])), Int(_init_arg_19830[])))
        _init_arg_19830 = glam_release!(_init_arg_19830, glam_args)
        _init_arg_19831 = glam_release!(_init_arg_19831, glam_args)
        __D_new_new_19824_nnz_count_19953 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
        _changed_19825 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_D_new_new_19824, _D_prev_19806, _active_19807, _changed_19825, D, G, ) = kernel_4cc451fe6f3f494ca10cf9e053b79206(_D_new_new_19824, _D_prev_19806, _active_19807, D, G, _changed_19825)
        _init_arg_19931 = glam_size(_active_19807, 0)
        _init_arg_19932 = glam_size(_active_19807, 1)
        __active_19807_alt_19930 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_19931[]) * Int(_init_arg_19932[]))), Int(_init_arg_19932[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_19931[]) + 1)), zeros(Bool, Int(_init_arg_19931[]) * Int(_init_arg_19932[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_19931[])))
        _init_arg_19931 = glam_release!(_init_arg_19931, glam_args)
        _init_arg_19932 = glam_release!(_init_arg_19932, glam_args)
        __active_19807_in_dense_19933 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (__active_19807_alt_19930, __active_19807_in_dense_19933, _D_new_new_19824, _D_prev_19806, _active_19807, _changed_19825, D, G, ) = kernel_934580076ea34fd798cb8868116d7159(__active_19807_alt_19930, _D_new_new_19824, _D_prev_19806, _active_19807, _changed_19825, D, G, __active_19807_in_dense_19933)
        _init_arg_19950 = glam_size(_D_new_new_19824, 0)
        _init_arg_19951 = glam_size(_D_new_new_19824, 1)
        __D_new_new_19824_alt_19949 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_19950[]) * Int(_init_arg_19951[]))), Int(_init_arg_19951[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_19950[]) + 1)), zeros(Bool, Int(_init_arg_19950[]) * Int(_init_arg_19951[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_19950[])))
        _init_arg_19950 = glam_release!(_init_arg_19950, glam_args)
        _init_arg_19951 = glam_release!(_init_arg_19951, glam_args)
        __D_new_new_19824_in_dense_19952 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (__D_new_new_19824_alt_19949, __D_new_new_19824_in_dense_19952, __active_19807_alt_19930, __active_19807_in_dense_19933, _D_new_new_19824, _D_prev_19806, _active_19807, _changed_19825, D, G, ) = kernel_338594ad93104123a9dc1de7d5d67085(__D_new_new_19824_alt_19949, __active_19807_alt_19930, __active_19807_in_dense_19933, _D_new_new_19824, _D_prev_19806, _active_19807, _changed_19825, D, G, __D_new_new_19824_in_dense_19952)
        _G_stored_19960 = glam_dimension_size(G, 1)
        _G_stored_19973 = glam_dimension_size(G, 1)
        while _changed_19825[]
            _changed_19825 = glam_release!(_changed_19825, glam_args)
            __D_new_new_19824_in_dense_19952 = glam_release!(__D_new_new_19824_in_dense_19952, glam_args)
            if __active_19807_in_dense_19933[]
                __active_19807_in_dense_19933 = glam_release!(__active_19807_in_dense_19933, glam_args)
                __D_new_new_19824_size_19955 = glam_size(_D_new_new_19824, 0)
                __D_new_new_19824_size_19956 = glam_size(_D_new_new_19824, 1)
                __active_19807_stored_19957 = glam_nnz(_active_19807, __active_19807_nnz_count_19934, 0)
                __active_19807_stored_19958 = glam_nnz(_active_19807, __active_19807_nnz_count_19934, 1)
                _G_size_19959 = glam_size(G, 0)
                __D_new_new_19824_est_19961 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __D_new_new_19824_use_dense_19954 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_new_new_19824_alt_19949, __D_new_new_19824_use_dense_19954, __active_19807_alt_19930, _D_new_new_19824, _D_prev_19806, _G_stored_19960, _G_stored_19973, _active_19807, D, G, ) = kernel_2af7e121b1fb4d6383f29509ce0d17a3(__active_19807_stored_19957, __active_19807_stored_19958, _G_size_19959, _G_stored_19960, __D_new_new_19824_size_19955, __D_new_new_19824_size_19956, __D_new_new_19824_alt_19949, __active_19807_alt_19930, _D_new_new_19824, _D_prev_19806, _G_stored_19973, _active_19807, D, G, __D_new_new_19824_est_19961, __D_new_new_19824_use_dense_19954)
                __D_new_new_19824_est_19961 = glam_release!(__D_new_new_19824_est_19961, glam_args)
                __D_new_new_19824_size_19955 = glam_release!(__D_new_new_19824_size_19955, glam_args)
                __D_new_new_19824_size_19956 = glam_release!(__D_new_new_19824_size_19956, glam_args)
                __active_19807_stored_19957 = glam_release!(__active_19807_stored_19957, glam_args)
                __active_19807_stored_19958 = glam_release!(__active_19807_stored_19958, glam_args)
                _G_size_19959 = glam_release!(_G_size_19959, glam_args)
                if __D_new_new_19824_use_dense_19954[]
                    __D_new_new_19824_nnz_count_19953 = glam_release!(__D_new_new_19824_nnz_count_19953, glam_args)
                    _D_new_new_19824 = glam_release!(_D_new_new_19824, glam_args)
                    _D_new_new_19824 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_active_19807, 0), finch_size(G, 1), ))
                    __D_new_new_19824_nnz_count_19953 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    (__D_new_new_19824_alt_19949, __active_19807_alt_19930, _D_new_new_19824, _D_prev_19806, _G_stored_19960, _G_stored_19973, _active_19807, D, G, __D_new_new_19824_nnz_count_19953, ) = kernel_af9ef4670a0248cda49fc671f8d9b937(_active_19807, G, __D_new_new_19824_alt_19949, __active_19807_alt_19930, _D_prev_19806, _G_stored_19960, _G_stored_19973, D, _D_new_new_19824, __D_new_new_19824_nnz_count_19953, finch_size(_active_19807, 0), finch_size(_active_19807, 1), finch_size(G, 1))
                    __D_new_new_19824_use_dense_19954 = glam_release!(__D_new_new_19824_use_dense_19954, glam_args)
                    __D_new_new_19824_stored_19962 = glam_nnz(_D_new_new_19824, __D_new_new_19824_nnz_count_19953, 0)
                    __D_new_new_19824_stored_19963 = glam_nnz(_D_new_new_19824, __D_new_new_19824_nnz_count_19953, 1)
                    __D_new_new_19824_size_19964 = glam_size(_D_new_new_19824, 0)
                    __D_new_new_19824_size_19965 = glam_size(_D_new_new_19824, 1)
                    __D_new_new_19824_use_dense_19954 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __D_new_new_19824_to_sparse_19966 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_new_new_19824_alt_19949, __D_new_new_19824_to_sparse_19966, __D_new_new_19824_use_dense_19954, __active_19807_alt_19930, _D_new_new_19824, _D_prev_19806, _G_stored_19960, _G_stored_19973, _active_19807, D, G, ) = kernel_8c1b616f97e443f1b2da30c56296a93b(__D_new_new_19824_stored_19962, __D_new_new_19824_stored_19963, __D_new_new_19824_size_19964, __D_new_new_19824_size_19965, __D_new_new_19824_alt_19949, __active_19807_alt_19930, _D_new_new_19824, _D_prev_19806, _G_stored_19960, _G_stored_19973, _active_19807, D, G, __D_new_new_19824_use_dense_19954, __D_new_new_19824_to_sparse_19966)
                    __D_new_new_19824_size_19964 = glam_release!(__D_new_new_19824_size_19964, glam_args)
                    __D_new_new_19824_size_19965 = glam_release!(__D_new_new_19824_size_19965, glam_args)
                    __D_new_new_19824_stored_19962 = glam_release!(__D_new_new_19824_stored_19962, glam_args)
                    __D_new_new_19824_stored_19963 = glam_release!(__D_new_new_19824_stored_19963, glam_args)
                    if __D_new_new_19824_to_sparse_19966[]
                        __D_new_new_19824_to_sparse_19966 = glam_release!(__D_new_new_19824_to_sparse_19966, glam_args)
                        __D_new_new_19824_alt_19949 = glam_release!(__D_new_new_19824_alt_19949, glam_args)
                        __D_new_new_19824_alt_19949 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_new_new_19824, 0), finch_size(_D_new_new_19824, 1), ))
                        (__D_new_new_19824_alt_19949, __D_new_new_19824_use_dense_19954, __active_19807_alt_19930, _D_new_new_19824, _D_prev_19806, _G_stored_19960, _G_stored_19973, _active_19807, D, G, ) = kernel_b3b632e56d6b410fa4e6816d0c967a9f(_D_new_new_19824, __D_new_new_19824_use_dense_19954, __active_19807_alt_19930, _D_prev_19806, _G_stored_19960, _G_stored_19973, _active_19807, D, G, __D_new_new_19824_alt_19949, finch_size(_D_new_new_19824, 0), finch_size(_D_new_new_19824, 1))
                    else
                        __D_new_new_19824_to_sparse_19966 = glam_release!(__D_new_new_19824_to_sparse_19966, glam_args)
                    end
                else
                    __D_new_new_19824_alt_19949 = glam_release!(__D_new_new_19824_alt_19949, glam_args)
                    __D_new_new_19824_alt_19949 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_19807, 0), finch_size(G, 1), ))
                    (__D_new_new_19824_alt_19949, __D_new_new_19824_use_dense_19954, __active_19807_alt_19930, _D_new_new_19824, _D_prev_19806, _G_stored_19960, _G_stored_19973, _active_19807, D, G, ) = kernel_9d3066542c914957a1cc3d5149ed00bf(_active_19807, G, __D_new_new_19824_use_dense_19954, __active_19807_alt_19930, _D_new_new_19824, _D_prev_19806, _G_stored_19960, _G_stored_19973, D, __D_new_new_19824_alt_19949, finch_size(_active_19807, 0), finch_size(_active_19807, 1), finch_size(G, 1))
                end
                __D_new_new_19824_in_dense_19952 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_new_new_19824_alt_19949, __D_new_new_19824_in_dense_19952, __active_19807_alt_19930, _D_new_new_19824, _D_prev_19806, _G_stored_19960, _G_stored_19973, _active_19807, D, G, ) = kernel_976d190c751a4ed98b36efb3cd16ebc3(__D_new_new_19824_use_dense_19954, __D_new_new_19824_alt_19949, __active_19807_alt_19930, _D_new_new_19824, _D_prev_19806, _G_stored_19960, _G_stored_19973, _active_19807, D, G, __D_new_new_19824_in_dense_19952)
                __D_new_new_19824_use_dense_19954 = glam_release!(__D_new_new_19824_use_dense_19954, glam_args)
            else
                __active_19807_in_dense_19933 = glam_release!(__active_19807_in_dense_19933, glam_args)
                __D_new_new_19824_size_19968 = glam_size(_D_new_new_19824, 0)
                __D_new_new_19824_size_19969 = glam_size(_D_new_new_19824, 1)
                ___active_19807_alt_19930_size_19970 = glam_size(__active_19807_alt_19930, 0)
                ___active_19807_alt_19930_stored_19971 = glam_dimension_size(__active_19807_alt_19930, 1)
                _G_size_19972 = glam_size(G, 0)
                __D_new_new_19824_est_19974 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __D_new_new_19824_use_dense_19967 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_new_new_19824_alt_19949, __D_new_new_19824_use_dense_19967, __active_19807_alt_19930, _D_new_new_19824, _D_prev_19806, _G_stored_19960, _G_stored_19973, _active_19807, D, G, ) = kernel_65d91ff56d5b4b899fdb84459750165e(___active_19807_alt_19930_size_19970, ___active_19807_alt_19930_stored_19971, _G_size_19972, _G_stored_19973, __D_new_new_19824_size_19968, __D_new_new_19824_size_19969, __D_new_new_19824_alt_19949, __active_19807_alt_19930, _D_new_new_19824, _D_prev_19806, _G_stored_19960, _active_19807, D, G, __D_new_new_19824_est_19974, __D_new_new_19824_use_dense_19967)
                ___active_19807_alt_19930_size_19970 = glam_release!(___active_19807_alt_19930_size_19970, glam_args)
                ___active_19807_alt_19930_stored_19971 = glam_release!(___active_19807_alt_19930_stored_19971, glam_args)
                __D_new_new_19824_est_19974 = glam_release!(__D_new_new_19824_est_19974, glam_args)
                __D_new_new_19824_size_19968 = glam_release!(__D_new_new_19824_size_19968, glam_args)
                __D_new_new_19824_size_19969 = glam_release!(__D_new_new_19824_size_19969, glam_args)
                _G_size_19972 = glam_release!(_G_size_19972, glam_args)
                if __D_new_new_19824_use_dense_19967[]
                    __D_new_new_19824_nnz_count_19953 = glam_release!(__D_new_new_19824_nnz_count_19953, glam_args)
                    _D_new_new_19824 = glam_release!(_D_new_new_19824, glam_args)
                    _D_new_new_19824 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_19807_alt_19930, 0), finch_size(G, 1), ))
                    __D_new_new_19824_nnz_count_19953 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    (__D_new_new_19824_alt_19949, __active_19807_alt_19930, _D_new_new_19824, _D_prev_19806, _G_stored_19960, _G_stored_19973, _active_19807, D, G, __D_new_new_19824_nnz_count_19953, ) = kernel_6e576d9df9ba4ee79c3f3de5be163edf(__active_19807_alt_19930, G, __D_new_new_19824_alt_19949, _D_prev_19806, _G_stored_19960, _G_stored_19973, _active_19807, D, _D_new_new_19824, __D_new_new_19824_nnz_count_19953, finch_size(__active_19807_alt_19930, 0), finch_size(__active_19807_alt_19930, 1), finch_size(G, 1))
                    __D_new_new_19824_use_dense_19967 = glam_release!(__D_new_new_19824_use_dense_19967, glam_args)
                    __D_new_new_19824_stored_19975 = glam_nnz(_D_new_new_19824, __D_new_new_19824_nnz_count_19953, 0)
                    __D_new_new_19824_stored_19976 = glam_nnz(_D_new_new_19824, __D_new_new_19824_nnz_count_19953, 1)
                    __D_new_new_19824_size_19977 = glam_size(_D_new_new_19824, 0)
                    __D_new_new_19824_size_19978 = glam_size(_D_new_new_19824, 1)
                    __D_new_new_19824_use_dense_19967 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __D_new_new_19824_to_sparse_19979 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_new_new_19824_alt_19949, __D_new_new_19824_to_sparse_19979, __D_new_new_19824_use_dense_19967, __active_19807_alt_19930, _D_new_new_19824, _D_prev_19806, _G_stored_19960, _G_stored_19973, _active_19807, D, G, ) = kernel_8c1b616f97e443f1b2da30c56296a93b(__D_new_new_19824_stored_19975, __D_new_new_19824_stored_19976, __D_new_new_19824_size_19977, __D_new_new_19824_size_19978, __D_new_new_19824_alt_19949, __active_19807_alt_19930, _D_new_new_19824, _D_prev_19806, _G_stored_19960, _G_stored_19973, _active_19807, D, G, __D_new_new_19824_use_dense_19967, __D_new_new_19824_to_sparse_19979)
                    __D_new_new_19824_size_19977 = glam_release!(__D_new_new_19824_size_19977, glam_args)
                    __D_new_new_19824_size_19978 = glam_release!(__D_new_new_19824_size_19978, glam_args)
                    __D_new_new_19824_stored_19975 = glam_release!(__D_new_new_19824_stored_19975, glam_args)
                    __D_new_new_19824_stored_19976 = glam_release!(__D_new_new_19824_stored_19976, glam_args)
                    if __D_new_new_19824_to_sparse_19979[]
                        __D_new_new_19824_to_sparse_19979 = glam_release!(__D_new_new_19824_to_sparse_19979, glam_args)
                        __D_new_new_19824_alt_19949 = glam_release!(__D_new_new_19824_alt_19949, glam_args)
                        __D_new_new_19824_alt_19949 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_new_new_19824, 0), finch_size(_D_new_new_19824, 1), ))
                        (__D_new_new_19824_alt_19949, __D_new_new_19824_use_dense_19967, __active_19807_alt_19930, _D_new_new_19824, _D_prev_19806, _G_stored_19960, _G_stored_19973, _active_19807, D, G, ) = kernel_b3b632e56d6b410fa4e6816d0c967a9f(_D_new_new_19824, __D_new_new_19824_use_dense_19967, __active_19807_alt_19930, _D_prev_19806, _G_stored_19960, _G_stored_19973, _active_19807, D, G, __D_new_new_19824_alt_19949, finch_size(_D_new_new_19824, 0), finch_size(_D_new_new_19824, 1))
                    else
                        __D_new_new_19824_to_sparse_19979 = glam_release!(__D_new_new_19824_to_sparse_19979, glam_args)
                    end
                else
                    __D_new_new_19824_alt_19949 = glam_release!(__D_new_new_19824_alt_19949, glam_args)
                    __D_new_new_19824_alt_19949 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__active_19807_alt_19930, 0), finch_size(G, 1), ))
                    (__D_new_new_19824_alt_19949, __D_new_new_19824_use_dense_19967, __active_19807_alt_19930, _D_new_new_19824, _D_prev_19806, _G_stored_19960, _G_stored_19973, _active_19807, D, G, ) = kernel_2c8cce1590024ea2bf820a9f68d8a303(__active_19807_alt_19930, G, __D_new_new_19824_use_dense_19967, _D_new_new_19824, _D_prev_19806, _G_stored_19960, _G_stored_19973, _active_19807, D, __D_new_new_19824_alt_19949, finch_size(__active_19807_alt_19930, 0), finch_size(__active_19807_alt_19930, 1), finch_size(G, 1))
                end
                __D_new_new_19824_in_dense_19952 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_new_new_19824_alt_19949, __D_new_new_19824_in_dense_19952, __active_19807_alt_19930, _D_new_new_19824, _D_prev_19806, _G_stored_19960, _G_stored_19973, _active_19807, D, G, ) = kernel_976d190c751a4ed98b36efb3cd16ebc3(__D_new_new_19824_use_dense_19967, __D_new_new_19824_alt_19949, __active_19807_alt_19930, _D_new_new_19824, _D_prev_19806, _G_stored_19960, _G_stored_19973, _active_19807, D, G, __D_new_new_19824_in_dense_19952)
                __D_new_new_19824_use_dense_19967 = glam_release!(__D_new_new_19824_use_dense_19967, glam_args)
            end
            if __D_new_new_19824_in_dense_19952[]
                (__D_new_new_19824_alt_19949, __D_new_new_19824_in_dense_19952, __active_19807_alt_19930, _D_new_new_19824, _D_prev_19806, _G_stored_19960, _G_stored_19973, _active_19807, D, G, ) = kernel_5633ef7f137949159278ec41d336637f(D, _D_new_new_19824, __D_new_new_19824_alt_19949, __D_new_new_19824_in_dense_19952, __active_19807_alt_19930, _D_prev_19806, _G_stored_19960, _G_stored_19973, _active_19807, G, finch_size(D, 0), finch_size(D, 1))
                __active_19807_size_19936 = glam_size(_active_19807, 0)
                __active_19807_size_19937 = glam_size(_active_19807, 1)
                _D_stored_19938 = glam_dimension_size(D, 0)
                _D_stored_19939 = glam_dimension_size(D, 1)
                __D_new_new_19824_stored_19940 = glam_nnz(_D_new_new_19824, __D_new_new_19824_nnz_count_19953, 0)
                __D_new_new_19824_stored_19941 = glam_nnz(_D_new_new_19824, __D_new_new_19824_nnz_count_19953, 1)
                __active_19807_est_19942 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __active_19807_use_dense_19935 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_new_new_19824_alt_19949, __D_new_new_19824_in_dense_19952, __active_19807_alt_19930, __active_19807_use_dense_19935, _D_new_new_19824, _D_prev_19806, _G_stored_19960, _G_stored_19973, _active_19807, D, G, ) = kernel_43c6079ad9034223bd060956dd4981b8(_D_stored_19938, _D_stored_19939, __D_new_new_19824_stored_19940, __D_new_new_19824_stored_19941, __active_19807_size_19936, __active_19807_size_19937, __D_new_new_19824_alt_19949, __D_new_new_19824_in_dense_19952, __active_19807_alt_19930, _D_new_new_19824, _D_prev_19806, _G_stored_19960, _G_stored_19973, _active_19807, D, G, __active_19807_est_19942, __active_19807_use_dense_19935)
                __D_new_new_19824_stored_19940 = glam_release!(__D_new_new_19824_stored_19940, glam_args)
                __D_new_new_19824_stored_19941 = glam_release!(__D_new_new_19824_stored_19941, glam_args)
                __active_19807_est_19942 = glam_release!(__active_19807_est_19942, glam_args)
                __active_19807_size_19936 = glam_release!(__active_19807_size_19936, glam_args)
                __active_19807_size_19937 = glam_release!(__active_19807_size_19937, glam_args)
                _D_stored_19938 = glam_release!(_D_stored_19938, glam_args)
                _D_stored_19939 = glam_release!(_D_stored_19939, glam_args)
                if __active_19807_use_dense_19935[]
                    __active_19807_nnz_count_19934 = glam_release!(__active_19807_nnz_count_19934, glam_args)
                    _active_19807 = glam_release!(_active_19807, glam_args)
                    _active_19807 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_new_new_19824, 0), finch_size(_D_new_new_19824, 1), ))
                    __active_19807_nnz_count_19934 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    (__D_new_new_19824_alt_19949, __D_new_new_19824_in_dense_19952, __active_19807_alt_19930, _D_new_new_19824, _D_prev_19806, _G_stored_19960, _G_stored_19973, _active_19807, D, G, __active_19807_nnz_count_19934, ) = kernel_5f7b60d7d14a41878447292fc016a4e3(_D_new_new_19824, _D_prev_19806, D, __D_new_new_19824_alt_19949, __D_new_new_19824_in_dense_19952, __active_19807_alt_19930, _G_stored_19960, _G_stored_19973, G, _active_19807, __active_19807_nnz_count_19934, finch_size(_D_new_new_19824, 0), finch_size(_D_new_new_19824, 1))
                    __active_19807_use_dense_19935 = glam_release!(__active_19807_use_dense_19935, glam_args)
                    __active_19807_stored_19943 = glam_nnz(_active_19807, __active_19807_nnz_count_19934, 0)
                    __active_19807_stored_19944 = glam_nnz(_active_19807, __active_19807_nnz_count_19934, 1)
                    __active_19807_size_19945 = glam_size(_active_19807, 0)
                    __active_19807_size_19946 = glam_size(_active_19807, 1)
                    __active_19807_use_dense_19935 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __active_19807_to_sparse_19947 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_new_new_19824_alt_19949, __D_new_new_19824_in_dense_19952, __active_19807_alt_19930, __active_19807_to_sparse_19947, __active_19807_use_dense_19935, _D_new_new_19824, _D_prev_19806, _G_stored_19960, _G_stored_19973, _active_19807, D, G, ) = kernel_102a896724064efd9f6f8db8e232643e(__active_19807_stored_19943, __active_19807_stored_19944, __active_19807_size_19945, __active_19807_size_19946, __D_new_new_19824_alt_19949, __D_new_new_19824_in_dense_19952, __active_19807_alt_19930, _D_new_new_19824, _D_prev_19806, _G_stored_19960, _G_stored_19973, _active_19807, D, G, __active_19807_use_dense_19935, __active_19807_to_sparse_19947)
                    __active_19807_size_19945 = glam_release!(__active_19807_size_19945, glam_args)
                    __active_19807_size_19946 = glam_release!(__active_19807_size_19946, glam_args)
                    __active_19807_stored_19943 = glam_release!(__active_19807_stored_19943, glam_args)
                    __active_19807_stored_19944 = glam_release!(__active_19807_stored_19944, glam_args)
                    if __active_19807_to_sparse_19947[]
                        __active_19807_to_sparse_19947 = glam_release!(__active_19807_to_sparse_19947, glam_args)
                        __active_19807_alt_19930 = glam_release!(__active_19807_alt_19930, glam_args)
                        __active_19807_alt_19930 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_19807, 0), finch_size(_active_19807, 1), ))
                        (__D_new_new_19824_alt_19949, __D_new_new_19824_in_dense_19952, __active_19807_alt_19930, __active_19807_use_dense_19935, _D_new_new_19824, _D_prev_19806, _G_stored_19960, _G_stored_19973, _active_19807, D, G, ) = kernel_565a99494d6d4381b57afd37829569e9(_active_19807, __D_new_new_19824_alt_19949, __D_new_new_19824_in_dense_19952, __active_19807_use_dense_19935, _D_new_new_19824, _D_prev_19806, _G_stored_19960, _G_stored_19973, D, G, __active_19807_alt_19930, finch_size(_active_19807, 0), finch_size(_active_19807, 1))
                    else
                        __active_19807_to_sparse_19947 = glam_release!(__active_19807_to_sparse_19947, glam_args)
                    end
                else
                    __active_19807_alt_19930 = glam_release!(__active_19807_alt_19930, glam_args)
                    __active_19807_alt_19930 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_new_new_19824, 0), finch_size(_D_new_new_19824, 1), ))
                    (__D_new_new_19824_alt_19949, __D_new_new_19824_in_dense_19952, __active_19807_alt_19930, __active_19807_use_dense_19935, _D_new_new_19824, _D_prev_19806, _G_stored_19960, _G_stored_19973, _active_19807, D, G, ) = kernel_40a27836417547bd96083810aca1aa85(_D_new_new_19824, _D_prev_19806, D, __D_new_new_19824_alt_19949, __D_new_new_19824_in_dense_19952, __active_19807_use_dense_19935, _G_stored_19960, _G_stored_19973, _active_19807, G, __active_19807_alt_19930, finch_size(_D_new_new_19824, 0), finch_size(_D_new_new_19824, 1))
                end
            else
                (__D_new_new_19824_alt_19949, __D_new_new_19824_in_dense_19952, __active_19807_alt_19930, _D_new_new_19824, _D_prev_19806, _G_stored_19960, _G_stored_19973, _active_19807, D, G, ) = kernel_94334d8ebcf64863aecad52f96133789(D, __D_new_new_19824_alt_19949, __D_new_new_19824_in_dense_19952, __active_19807_alt_19930, _D_new_new_19824, _D_prev_19806, _G_stored_19960, _G_stored_19973, _active_19807, G, finch_size(D, 0), finch_size(D, 1))
                __active_19807_size_19936 = glam_size(_active_19807, 0)
                __active_19807_size_19937 = glam_size(_active_19807, 1)
                _D_stored_19938 = glam_dimension_size(D, 0)
                _D_stored_19939 = glam_dimension_size(D, 1)
                __D_new_new_19824_stored_19940 = glam_dimension_size(__D_new_new_19824_alt_19949, 0)
                __D_new_new_19824_stored_19941 = glam_dimension_size(__D_new_new_19824_alt_19949, 1)
                __active_19807_est_19942 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __active_19807_use_dense_19935 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_new_new_19824_alt_19949, __D_new_new_19824_in_dense_19952, __active_19807_alt_19930, __active_19807_use_dense_19935, _D_new_new_19824, _D_prev_19806, _G_stored_19960, _G_stored_19973, _active_19807, D, G, ) = kernel_43c6079ad9034223bd060956dd4981b8(_D_stored_19938, _D_stored_19939, __D_new_new_19824_stored_19940, __D_new_new_19824_stored_19941, __active_19807_size_19936, __active_19807_size_19937, __D_new_new_19824_alt_19949, __D_new_new_19824_in_dense_19952, __active_19807_alt_19930, _D_new_new_19824, _D_prev_19806, _G_stored_19960, _G_stored_19973, _active_19807, D, G, __active_19807_est_19942, __active_19807_use_dense_19935)
                __D_new_new_19824_stored_19940 = glam_release!(__D_new_new_19824_stored_19940, glam_args)
                __D_new_new_19824_stored_19941 = glam_release!(__D_new_new_19824_stored_19941, glam_args)
                __active_19807_est_19942 = glam_release!(__active_19807_est_19942, glam_args)
                __active_19807_size_19936 = glam_release!(__active_19807_size_19936, glam_args)
                __active_19807_size_19937 = glam_release!(__active_19807_size_19937, glam_args)
                _D_stored_19938 = glam_release!(_D_stored_19938, glam_args)
                _D_stored_19939 = glam_release!(_D_stored_19939, glam_args)
                if __active_19807_use_dense_19935[]
                    __active_19807_nnz_count_19934 = glam_release!(__active_19807_nnz_count_19934, glam_args)
                    _active_19807 = glam_release!(_active_19807, glam_args)
                    _active_19807 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__D_new_new_19824_alt_19949, 0), finch_size(__D_new_new_19824_alt_19949, 1), ))
                    __active_19807_nnz_count_19934 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    (__D_new_new_19824_alt_19949, __D_new_new_19824_in_dense_19952, __active_19807_alt_19930, _D_new_new_19824, _D_prev_19806, _G_stored_19960, _G_stored_19973, _active_19807, D, G, __active_19807_nnz_count_19934, ) = kernel_322a612b35cb41bb930302f589036157(__D_new_new_19824_alt_19949, _D_prev_19806, D, __D_new_new_19824_in_dense_19952, __active_19807_alt_19930, _D_new_new_19824, _G_stored_19960, _G_stored_19973, G, _active_19807, __active_19807_nnz_count_19934, finch_size(__D_new_new_19824_alt_19949, 0), finch_size(__D_new_new_19824_alt_19949, 1))
                    __active_19807_use_dense_19935 = glam_release!(__active_19807_use_dense_19935, glam_args)
                    __active_19807_stored_19943 = glam_nnz(_active_19807, __active_19807_nnz_count_19934, 0)
                    __active_19807_stored_19944 = glam_nnz(_active_19807, __active_19807_nnz_count_19934, 1)
                    __active_19807_size_19945 = glam_size(_active_19807, 0)
                    __active_19807_size_19946 = glam_size(_active_19807, 1)
                    __active_19807_use_dense_19935 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __active_19807_to_sparse_19947 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_new_new_19824_alt_19949, __D_new_new_19824_in_dense_19952, __active_19807_alt_19930, __active_19807_to_sparse_19947, __active_19807_use_dense_19935, _D_new_new_19824, _D_prev_19806, _G_stored_19960, _G_stored_19973, _active_19807, D, G, ) = kernel_102a896724064efd9f6f8db8e232643e(__active_19807_stored_19943, __active_19807_stored_19944, __active_19807_size_19945, __active_19807_size_19946, __D_new_new_19824_alt_19949, __D_new_new_19824_in_dense_19952, __active_19807_alt_19930, _D_new_new_19824, _D_prev_19806, _G_stored_19960, _G_stored_19973, _active_19807, D, G, __active_19807_use_dense_19935, __active_19807_to_sparse_19947)
                    __active_19807_size_19945 = glam_release!(__active_19807_size_19945, glam_args)
                    __active_19807_size_19946 = glam_release!(__active_19807_size_19946, glam_args)
                    __active_19807_stored_19943 = glam_release!(__active_19807_stored_19943, glam_args)
                    __active_19807_stored_19944 = glam_release!(__active_19807_stored_19944, glam_args)
                    if __active_19807_to_sparse_19947[]
                        __active_19807_to_sparse_19947 = glam_release!(__active_19807_to_sparse_19947, glam_args)
                        __active_19807_alt_19930 = glam_release!(__active_19807_alt_19930, glam_args)
                        __active_19807_alt_19930 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_19807, 0), finch_size(_active_19807, 1), ))
                        (__D_new_new_19824_alt_19949, __D_new_new_19824_in_dense_19952, __active_19807_alt_19930, __active_19807_use_dense_19935, _D_new_new_19824, _D_prev_19806, _G_stored_19960, _G_stored_19973, _active_19807, D, G, ) = kernel_565a99494d6d4381b57afd37829569e9(_active_19807, __D_new_new_19824_alt_19949, __D_new_new_19824_in_dense_19952, __active_19807_use_dense_19935, _D_new_new_19824, _D_prev_19806, _G_stored_19960, _G_stored_19973, D, G, __active_19807_alt_19930, finch_size(_active_19807, 0), finch_size(_active_19807, 1))
                    else
                        __active_19807_to_sparse_19947 = glam_release!(__active_19807_to_sparse_19947, glam_args)
                    end
                else
                    __active_19807_alt_19930 = glam_release!(__active_19807_alt_19930, glam_args)
                    __active_19807_alt_19930 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_new_new_19824_alt_19949, 0), finch_size(__D_new_new_19824_alt_19949, 1), ))
                    (__D_new_new_19824_alt_19949, __D_new_new_19824_in_dense_19952, __active_19807_alt_19930, __active_19807_use_dense_19935, _D_new_new_19824, _D_prev_19806, _G_stored_19960, _G_stored_19973, _active_19807, D, G, ) = kernel_820d06f7ff7e4ab0ba9ba446e47f5ed5(__D_new_new_19824_alt_19949, _D_prev_19806, D, __D_new_new_19824_in_dense_19952, __active_19807_use_dense_19935, _D_new_new_19824, _G_stored_19960, _G_stored_19973, _active_19807, G, __active_19807_alt_19930, finch_size(__D_new_new_19824_alt_19949, 0), finch_size(__D_new_new_19824_alt_19949, 1))
                end
            end
            __active_19807_in_dense_19933 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__D_new_new_19824_alt_19949, __D_new_new_19824_in_dense_19952, __active_19807_alt_19930, __active_19807_in_dense_19933, __active_19807_use_dense_19935, _D_new_new_19824, _D_prev_19806, _G_stored_19960, _G_stored_19973, _active_19807, D, G, ) = kernel_59d828fe0c5f405fa758eb6f8c4e4c36(__active_19807_use_dense_19935, __D_new_new_19824_alt_19949, __D_new_new_19824_in_dense_19952, __active_19807_alt_19930, _D_new_new_19824, _D_prev_19806, _G_stored_19960, _G_stored_19973, _active_19807, D, G, __active_19807_in_dense_19933)
            if __active_19807_use_dense_19935[]
                __active_19807_use_dense_19935 = glam_release!(__active_19807_use_dense_19935, glam_args)
                _changed_19825 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_new_new_19824_alt_19949, __D_new_new_19824_in_dense_19952, __active_19807_alt_19930, __active_19807_in_dense_19933, _D_new_new_19824, _D_prev_19806, _G_stored_19960, _G_stored_19973, _active_19807, _changed_19825, D, G, ) = kernel_eca74768c28641e1844ba5f11a1edbd7(_active_19807, D, _D_prev_19806, __D_new_new_19824_alt_19949, __D_new_new_19824_in_dense_19952, __active_19807_alt_19930, __active_19807_in_dense_19933, _D_new_new_19824, _G_stored_19960, _G_stored_19973, G, _changed_19825, finch_size(_active_19807, 0), finch_size(_active_19807, 1))
            else
                __active_19807_use_dense_19935 = glam_release!(__active_19807_use_dense_19935, glam_args)
                _changed_19825 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_new_new_19824_alt_19949, __D_new_new_19824_in_dense_19952, __active_19807_alt_19930, __active_19807_in_dense_19933, _D_new_new_19824, _D_prev_19806, _G_stored_19960, _G_stored_19973, _active_19807, _changed_19825, D, G, ) = kernel_d3495c1a1885443aa71e5394191db556(__active_19807_alt_19930, D, _D_prev_19806, __D_new_new_19824_alt_19949, __D_new_new_19824_in_dense_19952, __active_19807_in_dense_19933, _D_new_new_19824, _G_stored_19960, _G_stored_19973, _active_19807, G, _changed_19825, finch_size(__active_19807_alt_19930, 0), finch_size(__active_19807_alt_19930, 1))
            end
        end
        _changed_19825 = glam_release!(_changed_19825, glam_args)
        __active_19807_in_alt_19948 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (__D_new_new_19824_in_dense_19952, __active_19807_in_alt_19948, D, ) = kernel_7e46239a40264e1ca839019e875dd0ea(__active_19807_in_dense_19933, __D_new_new_19824_in_dense_19952, D, __active_19807_in_alt_19948)
        __D_new_new_19824_alt_19949 = glam_release!(__D_new_new_19824_alt_19949, glam_args)
        __D_new_new_19824_nnz_count_19953 = glam_release!(__D_new_new_19824_nnz_count_19953, glam_args)
        __active_19807_alt_19930 = glam_release!(__active_19807_alt_19930, glam_args)
        __active_19807_in_dense_19933 = glam_release!(__active_19807_in_dense_19933, glam_args)
        __active_19807_nnz_count_19934 = glam_release!(__active_19807_nnz_count_19934, glam_args)
        _D_new_new_19824 = glam_release!(_D_new_new_19824, glam_args)
        _D_prev_19806 = glam_release!(_D_prev_19806, glam_args)
        _G_stored_19960 = glam_release!(_G_stored_19960, glam_args)
        _G_stored_19973 = glam_release!(_G_stored_19973, glam_args)
        _active_19807 = glam_release!(_active_19807, glam_args)
        if __active_19807_in_alt_19948[]
            __active_19807_in_alt_19948 = glam_release!(__active_19807_in_alt_19948, glam_args)
        else
            __active_19807_in_alt_19948 = glam_release!(__active_19807_in_alt_19948, glam_args)
        end
        __D_new_new_19824_in_alt_19980 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (__D_new_new_19824_in_alt_19980, D, ) = kernel_ef7ffea66da240839f416ab293975134(__D_new_new_19824_in_dense_19952, D, __D_new_new_19824_in_alt_19980)
        __D_new_new_19824_in_dense_19952 = glam_release!(__D_new_new_19824_in_dense_19952, glam_args)
        if __D_new_new_19824_in_alt_19980[]
            __D_new_new_19824_in_alt_19980 = glam_release!(__D_new_new_19824_in_alt_19980, glam_args)
        else
            __D_new_new_19824_in_alt_19980 = glam_release!(__D_new_new_19824_in_alt_19980, glam_args)
        end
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
