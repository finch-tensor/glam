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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = 1
        v4 = 1
    Finch.@finch_kernel function kernel_dbeaafd0d5c54e9293bd2b76538df92a(v0,v1,v2,v3,v4)
        v2 .= Inf
        for v9 = 1:v3
            for v10 = 1:v4
                v2[v10,v9] <<Finch.initwrite(Inf)>>= ifelse(v0[v10,v9],0.0,Inf)
            end
        end
        return v2,v1
    end
end)

# block kernel 1
# arguments: #init_arg#20830 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#20831 :: FiberTensorFType(ElementLevelFType(fv=0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#20828 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #changed#20828, #init_arg#20830, #init_arg#20831, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_bc6bd21fdfc6472386f5a0731589e60a(v0,v1,v2,v3,v4)
        v4[] := true
        return v4,v0,v1,v2,v3
    end
end)

# block kernel 2
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #init_arg#20830 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#20831 :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#20832 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: #D_prev#20832, #init_arg#20830, #init_arg#20831, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = 1
        v6 = 1
    Finch.@finch_kernel function kernel_0075c3daf1bb4c43bfa8cc58ff1ea5d0(v0,v1,v2,v3,v4,v5,v6)
        v4 .= Inf
        for v11 = 1:v5
            for v12 = 1:v6
                v4[v12,v11] <<Finch.initwrite(Inf)>>= v0[v12,v11]
            end
        end
        return v4,v1,v2,v0,v3
    end
end)

# block kernel 3
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#20832 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#20833 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #changed#20828 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_nnz_count#20842 :: FiberTensorFType(ElementLevelFType(fv=0)), ##changed#20828_local#20951 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool), ##D_new_nnz_count#20842_local#20954 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: #D_prev#20832, #active#20833, #changed#20828, D, D_new, G, #D_new_nnz_count#20842
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Scalar{false, Bool}(false)
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = 1
        v10 = 1
    Finch.@finch_kernel function kernel_3fc9bc47740c4c8bba10b6f60a34b1ba(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v4 .= Inf
        for v19 = 1:v9
            for v20 = 1:v10
                let v21 = v0[v20,v19]
                    if !isequal(v21,Inf)
                        for v22 = 1:v10
                            v4[v22,v19] <<min>>= (v21 + v1[v22,v20])
                        end
                    end
                end
            end
        end
        v8 .= 0
        for v23 = 1:v9
            for v24 = 1:v10
                let v25 = v4[v24,v23]
                    v8[] += !isequal(v25,Inf)
                    v0[v24,v23] <<min>>= v25
                end
            end
        end
        v7 .= false
        for v26 = 1:v9
            for v27 = 1:v10
                v7[] |= !isequal(v0[v27,v26],v2[v27,v26])
            end
        end
        v5 .= false
        v5[] := v7[]
        v6 .= 0
        v6[] := v8[]
        return v2,v3,v5,v0,v4,v1,v6
    end
end)

# block kernel 4
# arguments: #D_new_alt#20838 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#20832 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#20833 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #changed#20828 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_new_in_dense#20841 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_new_alt#20838, #D_new_in_dense#20841, #D_prev#20832, #active#20833, #changed#20828, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_9b85cfd388934ff2a0f35b1415467508(v0,v1,v2,v3,v4,v5,v6,v7)
        v7[] := true
        return v0,v7,v1,v2,v3,v4,v5,v6
    end
end)

# block kernel 5
# arguments: ##active#20833_alt#20855 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #D_new_alt#20838 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_in_dense#20841 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#20832 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#20833 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #changed#20828 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#20833_in_dense#20858 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#20833_alt#20855, ##active#20833_in_dense#20858, #D_new_alt#20838, #D_new_in_dense#20841, #D_prev#20832, #active#20833, #changed#20828, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_6c0d9c10cbf0433097fa9afa8c312c9f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v9[] := true
        return v0,v9,v1,v2,v3,v4,v5,v6,v7,v8
    end
end)

# block kernel 6
# arguments: ###active#20833_alt#20855_size#20863 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#20833_alt#20855_size#20864 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#20833_size#20861 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#20833_size#20862 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#20833_alt#20855 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #D_new_alt#20838 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#20832 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#20833 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#20833_est#20865 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#20833_use_dense#20860 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#20833_alt#20855, ##active#20833_use_dense#20860, #D_new_alt#20838, #D_prev#20832, #active#20833, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_054ea3d428a54d24a450dcb2f2bad8e0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11[] := min((v0[] * v1[]),(v2[] * v3[]))
        v12[] := (v11[] > (0.04 * (v2[] * v3[])))
        return v4,v12,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 7
# arguments: #D_prev#20832 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#20833_alt#20855 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #D_new_alt#20838 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#20833 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##active#20833_nnz_count#20859 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#20833_nnz_count#20859_local#21101 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##active#20833_alt#20855, #D_new_alt#20838, #D_prev#20832, #active#20833, D, D_new, G, ##active#20833_nnz_count#20859
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = 1
        v10 = 1
    Finch.@finch_kernel function kernel_46839231c82141119ab250856bb7a313(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v8 .= 0
        for v23 = 1:v9
            for v24 = 1:v10
                let v25 = v1[v24,v23]
                    let v26 = v0[v24,v23]
                        v6[v24,v23] := !isequal(v26,v25)
                        v8[] += !isequal(!isequal(v26,v25),false)
                    end
                end
            end
        end
        v7 .= 0
        v7[] := v8[]
        return v2,v3,v0,v6,v1,v4,v5,v7
    end
end)

# block kernel 8
# arguments: ##active#20833_stored#20866 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20833_stored#20867 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20833_size#20868 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#20833_size#20869 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#20833_alt#20855 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #D_new_alt#20838 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#20832 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#20833 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#20833_use_dense#20860 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#20833_to_sparse#20870 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#20833_alt#20855, ##active#20833_to_sparse#20870, ##active#20833_use_dense#20860, #D_new_alt#20838, #D_prev#20832, #active#20833, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_dae6056f515849e5b402047615d3e1d4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= !(v11[])
        return v4,v12,v11,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 9
# arguments: #active#20833 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##active#20833_use_dense#20860 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_alt#20838 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#20832 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#20833_alt#20855 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##active#20833_alt#20855, ##active#20833_use_dense#20860, #D_new_alt#20838, #D_prev#20832, #active#20833, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = 1
        v9 = 1
    Finch.@finch_kernel function kernel_8603ced7b3624b48b3e1974c90eeb0dc(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v7 .= false
        for v22 = 1:v8
            for v23 = 1:v9
                let v24 = v0[v23,v22]
                    if !isequal(v24,false)
                        v7[v23,v22] <<Finch.initwrite(false)>>= v24
                    end
                end
            end
        end
        return v7,v1,v2,v3,v0,v4,v5,v6
    end
end)

# block kernel 10
# arguments: #D_prev#20832 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#20833_use_dense#20860 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_alt#20838 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #active#20833 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#20833_alt#20855 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##active#20833_alt#20855, ##active#20833_use_dense#20860, #D_new_alt#20838, #D_prev#20832, #active#20833, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = 1
        v9 = 1
    Finch.@finch_kernel function kernel_dbd98afc066344c1981cd17a8f6db553(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v7 .= false
        for v22 = 1:v8
            for v23 = 1:v9
                let v24 = v1[v23,v22]
                    let v25 = v0[v23,v22]
                        if !isequal(!isequal(v25,v24),false)
                            v7[v23,v22] <<Finch.initwrite(false)>>= !isequal(v25,v24)
                        end
                    end
                end
            end
        end
        return v7,v2,v3,v0,v4,v1,v5,v6
    end
end)

# block kernel 11
# arguments: ##active#20833_use_dense#20860 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#20833_alt#20855 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #D_new_alt#20838 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#20832 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#20833 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#20833_in_dense#20858 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#20833_alt#20855, ##active#20833_in_dense#20858, ##active#20833_use_dense#20860, #D_new_alt#20838, #D_prev#20832, #active#20833, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_d954c3707e1a4b07ac51c82b7164f256(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v8 .= false
        v8[] <<Finch.initwrite(false)>>= v0[]
        return v1,v8,v0,v2,v3,v4,v5,v6,v7
    end
end)

# block kernel 12
# arguments: #active#20833 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#20832 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#20833_alt#20855 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#20833_in_dense#20858 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_alt#20838 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#20833_alt#20855, ##active#20833_in_dense#20858, #D_new_alt#20838, #D_prev#20832, #active#20833, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = 1
        v9 = 1
    Finch.@finch_kernel function kernel_467c012136514897abda85a4ac5527e4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        for v22 = 1:v8
            for v23 = 1:v9
                if v0[v23,v22]
                    v2[v23,v22] := v1[v23,v22]
                end
            end
        end
        return v3,v4,v5,v2,v0,v1,v6,v7
    end
end)

# block kernel 13
# arguments: ##D_new_alt#20838_size#20846 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_alt#20838_size#20847 :: FiberTensorFType(ElementLevelFType(fv=0)), #D_new_size#20844 :: FiberTensorFType(ElementLevelFType(fv=0)), #D_new_size#20845 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#20833_alt#20855 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#20833_in_dense#20858 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_alt#20838 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#20832 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#20833 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_new_est#20848 :: FiberTensorFType(ElementLevelFType(fv=0)), #D_new_use_dense#20843 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#20833_alt#20855, ##active#20833_in_dense#20858, #D_new_alt#20838, #D_new_use_dense#20843, #D_prev#20832, #active#20833, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_d07ccea19a9f49bc99f2cf9c8c7d9fee(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12[] := min((v0[] * v1[]),(v2[] * v3[]))
        v13[] := (v12[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v6,v13,v7,v8,v9,v10,v11
    end
end)

# block kernel 14
# arguments: #active#20833 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#20833_alt#20855 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#20833_in_dense#20858 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_alt#20838 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#20832 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_new_nnz_count#20842 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_nnz_count#20842_local#21417 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##active#20833_alt#20855, ##active#20833_in_dense#20858, #D_new_alt#20838, #D_prev#20832, #active#20833, D, D_new, G, #D_new_nnz_count#20842
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = 1
        v11 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_15dd465e3a46496591652f8698c06e45(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v15)
        v7 .= Inf
        for v24 = 1:v10
            for v25 = 1:v11
                let v26 = v1[v25,v24]
                    let v27 = v0[v25,v24]
                        if !isequal(v27,false)
                            if !isequal(v26,Inf)
                                for v28 = 1:v15
                                    v7[v28,v24] <<min>>= (ifelse(v27,0,Inf) + v26 + v2[v28,v25])
                                end
                            end
                        end
                    end
                end
            end
        end
        v9 .= 0
        for v29 = 1:v10
            for v30 = 1:v15
                v9[] += !isequal(v7[v30,v29],Inf)
            end
        end
        v8 .= 0
        v8[] := v9[]
        return v3,v4,v5,v6,v0,v1,v7,v2,v8
    end
end)

# block kernel 15
# arguments: #D_new_stored#20849 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_stored#20850 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_size#20851 :: FiberTensorFType(ElementLevelFType(fv=0)), #D_new_size#20852 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#20833_alt#20855 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#20833_in_dense#20858 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_alt#20838 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#20832 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#20833 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_new_use_dense#20843 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_to_sparse#20853 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#20833_alt#20855, ##active#20833_in_dense#20858, #D_new_alt#20838, #D_new_to_sparse#20853, #D_new_use_dense#20843, #D_prev#20832, #active#20833, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_c1c1cbe9d2d84b9490131af8c8bf1dce(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= !(v12[])
        return v4,v5,v6,v13,v12,v7,v8,v9,v10,v11
    end
end)

# block kernel 16
# arguments: D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#20833_alt#20855 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#20833_in_dense#20858 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_use_dense#20843 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#20832 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#20833 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_new_alt#20838 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#20833_alt#20855, ##active#20833_in_dense#20858, #D_new_alt#20838, #D_new_use_dense#20843, #D_prev#20832, #active#20833, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = 1
        v10 = 1
    Finch.@finch_kernel function kernel_53c83be71512435ca115695deeea0689(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v8 .= Inf
        for v23 = 1:v9
            for v24 = 1:v10
                let v25 = v0[v24,v23]
                    if !isequal(v25,Inf)
                        v8[v24,v23] <<Finch.initwrite(Inf)>>= v25
                    end
                end
            end
        end
        return v1,v2,v8,v3,v4,v5,v6,v0,v7
    end
end)

# block kernel 17
# arguments: #active#20833 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#20833_alt#20855 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#20833_in_dense#20858 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_use_dense#20843 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#20832 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_new_alt#20838 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#20833_alt#20855, ##active#20833_in_dense#20858, #D_new_alt#20838, #D_new_use_dense#20843, #D_prev#20832, #active#20833, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = 1
        v10 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_68d6111685334d929132e89b27f696f9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v14)
        v8 .= Inf
        for v23 = 1:v9
            for v24 = 1:v10
                let v25 = v1[v24,v23]
                    let v26 = v0[v24,v23]
                        if !isequal(v26,false)
                            if !isequal(v25,Inf)
                                for v27 = 1:v14
                                    let v28 = v2[v27,v24]
                                        if !isequal((ifelse(v26,0,Inf) + v25 + v28),Inf)
                                            v8[v27,v23] <<min>>= (ifelse(v26,0,Inf) + v25 + v28)
                                        end
                                    end
                                end
                            end
                        end
                    end
                end
            end
        end
        return v3,v4,v8,v5,v6,v0,v1,v7,v2
    end
end)

# block kernel 18
# arguments: ##active#20833_alt#20855 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#20832 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#20833_in_dense#20858 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_alt#20838 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #active#20833 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#20833_alt#20855, ##active#20833_in_dense#20858, #D_new_alt#20838, #D_prev#20832, #active#20833, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = 1
        v9 = 1
    Finch.@finch_kernel function kernel_b6288e58f729419aa7ba8853da763d5a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        for v22 = 1:v8
            for v23 = 1:v9
                if v0[v23,v22]
                    v2[v23,v22] := v1[v23,v22]
                end
            end
        end
        return v0,v3,v4,v2,v5,v1,v6,v7
    end
end)

# block kernel 19
# arguments: ##D_new_alt#20838_size#20846 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_alt#20838_size#20847 :: FiberTensorFType(ElementLevelFType(fv=0)), #D_new_size#20844 :: FiberTensorFType(ElementLevelFType(fv=0)), #D_new_size#20845 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#20833_alt#20855 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#20833_in_dense#20858 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_alt#20838 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#20832 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#20833 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_new_est#20848 :: FiberTensorFType(ElementLevelFType(fv=0)), #D_new_use_dense#20843 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#20833_alt#20855, ##active#20833_in_dense#20858, #D_new_alt#20838, #D_new_use_dense#20843, #D_prev#20832, #active#20833, D, D_new, G
# reuses kernel_d07ccea19a9f49bc99f2cf9c8c7d9fee

# block kernel 20
# arguments: ##active#20833_alt#20855 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#20833_in_dense#20858 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_alt#20838 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#20832 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#20833 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_new_nnz_count#20842 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_nnz_count#20842_local#21610 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##active#20833_alt#20855, ##active#20833_in_dense#20858, #D_new_alt#20838, #D_prev#20832, #active#20833, D, D_new, G, #D_new_nnz_count#20842
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = 1
        v11 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_2efb2b17b354408f92fc52e1689aa0fe(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v15)
        v7 .= Inf
        for v24 = 1:v10
            for v25 = 1:v11
                let v26 = v1[v25,v24]
                    let v27 = v0[v25,v24]
                        if !isequal(v27,false)
                            if !isequal(v26,Inf)
                                for v28 = 1:v15
                                    v7[v28,v24] <<min>>= (ifelse(v27,0,Inf) + v26 + v2[v28,v25])
                                end
                            end
                        end
                    end
                end
            end
        end
        v9 .= 0
        for v29 = 1:v10
            for v30 = 1:v15
                v9[] += !isequal(v7[v30,v29],Inf)
            end
        end
        v8 .= 0
        v8[] := v9[]
        return v0,v3,v4,v5,v6,v1,v7,v2,v8
    end
end)

# block kernel 21
# arguments: #D_new_stored#20849 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_stored#20850 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_size#20851 :: FiberTensorFType(ElementLevelFType(fv=0)), #D_new_size#20852 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#20833_alt#20855 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#20833_in_dense#20858 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_alt#20838 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#20832 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#20833 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_new_use_dense#20843 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_to_sparse#20853 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#20833_alt#20855, ##active#20833_in_dense#20858, #D_new_alt#20838, #D_new_to_sparse#20853, #D_new_use_dense#20843, #D_prev#20832, #active#20833, D, D_new, G
# reuses kernel_c1c1cbe9d2d84b9490131af8c8bf1dce

# block kernel 22
# arguments: D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#20833_alt#20855 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#20833_in_dense#20858 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_use_dense#20843 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#20832 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#20833 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_new_alt#20838 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#20833_alt#20855, ##active#20833_in_dense#20858, #D_new_alt#20838, #D_new_use_dense#20843, #D_prev#20832, #active#20833, D, D_new, G
# reuses kernel_53c83be71512435ca115695deeea0689

# block kernel 23
# arguments: ##active#20833_alt#20855 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#20833_in_dense#20858 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_use_dense#20843 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#20832 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#20833 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_new_alt#20838 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#20833_alt#20855, ##active#20833_in_dense#20858, #D_new_alt#20838, #D_new_use_dense#20843, #D_prev#20832, #active#20833, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = 1
        v10 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_e5f043efc4594678ae93d169edb94f61(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v14)
        v8 .= Inf
        for v23 = 1:v9
            for v24 = 1:v10
                let v25 = v1[v24,v23]
                    let v26 = v0[v24,v23]
                        if !isequal(v26,false)
                            if !isequal(v25,Inf)
                                for v27 = 1:v14
                                    let v28 = v2[v27,v24]
                                        if !isequal((ifelse(v26,0,Inf) + v25 + v28),Inf)
                                            v8[v27,v23] <<min>>= (ifelse(v26,0,Inf) + v25 + v28)
                                        end
                                    end
                                end
                            end
                        end
                    end
                end
            end
        end
        return v0,v3,v8,v4,v5,v6,v1,v7,v2
    end
end)

# block kernel 24
# arguments: #D_new_use_dense#20843 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#20833_alt#20855 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#20833_in_dense#20858 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_alt#20838 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#20832 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#20833 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_new_in_dense#20841 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#20833_alt#20855, ##active#20833_in_dense#20858, #D_new_alt#20838, #D_new_in_dense#20841, #D_new_use_dense#20843, #D_prev#20832, #active#20833, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_eedec36e2cf54e228fcf9fb94a65b82e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v9 .= false
        v9[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v9,v0,v4,v5,v6,v7,v8
    end
end)

# block kernel 25
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#20833_alt#20855 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#20833_in_dense#20858 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_alt#20838 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_in_dense#20841 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#20832 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#20833 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#20833_alt#20855, ##active#20833_in_dense#20858, #D_new_alt#20838, #D_new_in_dense#20841, #D_prev#20832, #active#20833, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = 1
        v10 = 1
    Finch.@finch_kernel function kernel_292e67a9206643d7bba38f3fb3576c74(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        for v23 = 1:v9
            for v24 = 1:v10
                v0[v24,v23] <<min>>= v1[v24,v23]
            end
        end
        return v2,v3,v4,v5,v6,v7,v0,v1,v8
    end
end)

# block kernel 26
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_new_alt#20838 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#20833_alt#20855 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#20833_in_dense#20858 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_in_dense#20841 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#20832 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#20833 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#20833_alt#20855, ##active#20833_in_dense#20858, #D_new_alt#20838, #D_new_in_dense#20841, #D_prev#20832, #active#20833, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = 1
        v10 = 1
    Finch.@finch_kernel function kernel_0ed127ff33e1462fbabfd4962d794f9a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        for v23 = 1:v9
            for v24 = 1:v10
                v0[v24,v23] <<min>>= v1[v24,v23]
            end
        end
        return v2,v3,v1,v4,v5,v6,v0,v7,v8
    end
end)

# block kernel 27
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#20832 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#20833_alt#20855 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#20833_in_dense#20858 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_alt#20838 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_in_dense#20841 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#20833 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#20828 :: FiberTensorFType(ElementLevelFType(fv=False)), ##changed#20828_local#21828 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##active#20833_alt#20855, ##active#20833_in_dense#20858, #D_new_alt#20838, #D_new_in_dense#20841, #D_prev#20832, #active#20833, #changed#20828, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Scalar{false, Bool}(false)
        v11 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_39028659ea9f4aa98e4231f4a563d5c8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v10 .= false
        for v25 = 1:v11
            for v26 = 1:v12
                v10[] |= !isequal(v0[v26,v25],v1[v26,v25])
            end
        end
        v9 .= false
        v9[] := v10[]
        return v2,v3,v4,v5,v1,v6,v9,v0,v7,v8
    end
end)

# block kernel 28
# arguments: #D_new_in_dense#20841 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#20833_in_dense#20858 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_new_in_alt#20854 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#20833_in_dense#20858, #D_new_in_alt#20854, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_1d17e6d3ef7442adbec5e08175f5458e(v0,v1,v2,v3)
        v3 .= false
        v3[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v3,v2
    end
end)

# block kernel 29
# arguments: ##active#20833_in_dense#20858 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#20833_in_alt#20871 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#20833_in_alt#20871, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_2fc0e3da9c3a4369b1c328be7f8da7ed(v0,v1,v2)
        v2 .= false
        v2[] <<Finch.initwrite(false)>>= !(v0[])
        return v2,v1
    end
end)

glam_alloc_1(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Vector{Float64}(undef, d1 * d2)), d2), d1))
const GLAM_POOL_1 = glam_pool(typeof(glam_alloc_1(1, 1)))
glam_alloc_2() = Finch.Tensor(Finch.ElementLevel(false, Vector{Bool}(undef, 1)))
const GLAM_POOL_2 = glam_pool(typeof(glam_alloc_2()))
glam_alloc_3() = Finch.Tensor(Finch.ElementLevel(0, Vector{Int64}(undef, 1)))
const GLAM_POOL_3 = glam_pool(typeof(glam_alloc_3()))
glam_alloc_4(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Vector{Bool}(undef, d1 * d2)), d2), d1))
const GLAM_POOL_4 = glam_pool(typeof(glam_alloc_4(1, 1)))
glam_alloc_5(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), d1 * d2)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), zeros(Bool, d1 * d2), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_5 = glam_pool(typeof(glam_alloc_5(1, 1)))
glam_alloc_6(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), d1 * d2)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), zeros(Bool, d1 * d2), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_6 = glam_pool(typeof(glam_alloc_6(1, 1)))

function multi_source_sssp(G, S)
    local D, _init_arg_20830, _init_arg_20831, _changed_20828, _D_prev_20832, _active_20833, __active_20833_nnz_count_20859, D_new, _D_new_nnz_count_20842, __changed_20828_local_20951, __D_new_nnz_count_20842_local_20954, _init_arg_20839, _init_arg_20840, _D_new_alt_20838, _D_new_in_dense_20841, _init_arg_20856, _init_arg_20857, __active_20833_alt_20855, __active_20833_in_dense_20858, __active_20833_size_20861, __active_20833_size_20862, ___active_20833_alt_20855_size_20863, ___active_20833_alt_20855_size_20864, __active_20833_est_20865, __active_20833_use_dense_20860, ___active_20833_nnz_count_20859_local_21101, __active_20833_stored_20866, __active_20833_stored_20867, __active_20833_size_20868, __active_20833_size_20869, __active_20833_to_sparse_20870, _D_new_size_20844, _D_new_size_20845, __D_new_alt_20838_size_20846, __D_new_alt_20838_size_20847, _D_new_est_20848, _D_new_use_dense_20843, __D_new_nnz_count_20842_local_21417, _D_new_stored_20849, _D_new_stored_20850, _D_new_size_20851, _D_new_size_20852, _D_new_to_sparse_20853, __D_new_nnz_count_20842_local_21610, __changed_20828_local_21828, _D_new_in_alt_20854, __active_20833_in_alt_20871
    glam_args = (G, S, )
    D = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(S, 0), finch_size(S, 1), ))
    (D, G, ) = kernel_dbeaafd0d5c54e9293bd2b76538df92a(S, G, D, finch_size(S, 0), finch_size(S, 1))
    _init_arg_20830 = glam_size(D, 0)
    _init_arg_20831 = glam_size(D, 1)
    _changed_20828 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    (_changed_20828, _init_arg_20830, _init_arg_20831, D, G, ) = kernel_bc6bd21fdfc6472386f5a0731589e60a(_init_arg_20830, _init_arg_20831, D, G, _changed_20828)
    while _changed_20828[]
        _changed_20828 = glam_release!(_changed_20828, glam_args)
        _D_prev_20832 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
        (_D_prev_20832, _init_arg_20830, _init_arg_20831, D, G, ) = kernel_0075c3daf1bb4c43bfa8cc58ff1ea5d0(D, _init_arg_20830, _init_arg_20831, G, _D_prev_20832, finch_size(D, 0), finch_size(D, 1))
        _active_20833 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_20830[]) * Int(_init_arg_20831[]))), Int(_init_arg_20831[])), Int(_init_arg_20830[])))
        _init_arg_20830 = glam_release!(_init_arg_20830, glam_args)
        _init_arg_20831 = glam_release!(_init_arg_20831, glam_args)
        __active_20833_nnz_count_20859 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
        __active_20833_nnz_count_20859 = glam_release!(__active_20833_nnz_count_20859, glam_args)
        D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
        _changed_20828 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _D_new_nnz_count_20842 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        __changed_20828_local_20951 = Finch.Scalar{false, Bool}(false)
        __D_new_nnz_count_20842_local_20954 = Finch.Scalar{0, Int64}(0)
        (_D_prev_20832, _active_20833, _changed_20828, D, D_new, G, _D_new_nnz_count_20842, ) = kernel_3fc9bc47740c4c8bba10b6f60a34b1ba(D, G, _D_prev_20832, _active_20833, D_new, _changed_20828, _D_new_nnz_count_20842, __changed_20828_local_20951, __D_new_nnz_count_20842_local_20954, finch_size(D, 0), finch_size(D, 1))
        __D_new_nnz_count_20842_local_20954 = glam_release!(__D_new_nnz_count_20842_local_20954, glam_args)
        __changed_20828_local_20951 = glam_release!(__changed_20828_local_20951, glam_args)
        _D_new_nnz_count_20842 = glam_release!(_D_new_nnz_count_20842, glam_args)
        _init_arg_20839 = glam_size(D_new, 0)
        _init_arg_20840 = glam_size(D_new, 1)
        _D_new_alt_20838 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_20839[]) * Int(_init_arg_20840[]))), Int(_init_arg_20840[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_20839[]) + 1)), zeros(Bool, Int(_init_arg_20839[]) * Int(_init_arg_20840[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_20839[])))
        _init_arg_20839 = glam_release!(_init_arg_20839, glam_args)
        _init_arg_20840 = glam_release!(_init_arg_20840, glam_args)
        _D_new_in_dense_20841 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (_D_new_alt_20838, _D_new_in_dense_20841, _D_prev_20832, _active_20833, _changed_20828, D, D_new, G, ) = kernel_9b85cfd388934ff2a0f35b1415467508(_D_new_alt_20838, _D_prev_20832, _active_20833, _changed_20828, D, D_new, G, _D_new_in_dense_20841)
        _init_arg_20856 = glam_size(_active_20833, 0)
        _init_arg_20857 = glam_size(_active_20833, 1)
        __active_20833_alt_20855 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_20856[]) * Int(_init_arg_20857[]))), Int(_init_arg_20857[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_20856[]) + 1)), zeros(Bool, Int(_init_arg_20856[]) * Int(_init_arg_20857[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_20856[])))
        _init_arg_20856 = glam_release!(_init_arg_20856, glam_args)
        _init_arg_20857 = glam_release!(_init_arg_20857, glam_args)
        __active_20833_in_dense_20858 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (__active_20833_alt_20855, __active_20833_in_dense_20858, _D_new_alt_20838, _D_new_in_dense_20841, _D_prev_20832, _active_20833, _changed_20828, D, D_new, G, ) = kernel_6c0d9c10cbf0433097fa9afa8c312c9f(__active_20833_alt_20855, _D_new_alt_20838, _D_new_in_dense_20841, _D_prev_20832, _active_20833, _changed_20828, D, D_new, G, __active_20833_in_dense_20858)
        while _changed_20828[]
            _changed_20828 = glam_release!(_changed_20828, glam_args)
            __active_20833_size_20861 = glam_size(_active_20833, 0)
            __active_20833_in_dense_20858 = glam_release!(__active_20833_in_dense_20858, glam_args)
            _D_new_in_dense_20841 = glam_release!(_D_new_in_dense_20841, glam_args)
            __active_20833_size_20862 = glam_size(_active_20833, 1)
            ___active_20833_alt_20855_size_20863 = glam_size(__active_20833_alt_20855, 0)
            ___active_20833_alt_20855_size_20864 = glam_size(__active_20833_alt_20855, 1)
            __active_20833_est_20865 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            __active_20833_use_dense_20860 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__active_20833_alt_20855, __active_20833_use_dense_20860, _D_new_alt_20838, _D_prev_20832, _active_20833, D, D_new, G, ) = kernel_054ea3d428a54d24a450dcb2f2bad8e0(___active_20833_alt_20855_size_20863, ___active_20833_alt_20855_size_20864, __active_20833_size_20861, __active_20833_size_20862, __active_20833_alt_20855, _D_new_alt_20838, _D_prev_20832, _active_20833, D, D_new, G, __active_20833_est_20865, __active_20833_use_dense_20860)
            ___active_20833_alt_20855_size_20863 = glam_release!(___active_20833_alt_20855_size_20863, glam_args)
            ___active_20833_alt_20855_size_20864 = glam_release!(___active_20833_alt_20855_size_20864, glam_args)
            __active_20833_est_20865 = glam_release!(__active_20833_est_20865, glam_args)
            __active_20833_size_20861 = glam_release!(__active_20833_size_20861, glam_args)
            __active_20833_size_20862 = glam_release!(__active_20833_size_20862, glam_args)
            if __active_20833_use_dense_20860[]
                _active_20833 = glam_release!(_active_20833, glam_args)
                _active_20833 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_D_prev_20832, 0), finch_size(_D_prev_20832, 1), ))
                __active_20833_nnz_count_20859 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                ___active_20833_nnz_count_20859_local_21101 = Finch.Scalar{0, Int64}(0)
                (__active_20833_alt_20855, _D_new_alt_20838, _D_prev_20832, _active_20833, D, D_new, G, __active_20833_nnz_count_20859, ) = kernel_46839231c82141119ab250856bb7a313(_D_prev_20832, D, __active_20833_alt_20855, _D_new_alt_20838, D_new, G, _active_20833, __active_20833_nnz_count_20859, ___active_20833_nnz_count_20859_local_21101, finch_size(_D_prev_20832, 0), finch_size(_D_prev_20832, 1))
                ___active_20833_nnz_count_20859_local_21101 = glam_release!(___active_20833_nnz_count_20859_local_21101, glam_args)
                __active_20833_use_dense_20860 = glam_release!(__active_20833_use_dense_20860, glam_args)
                __active_20833_stored_20866 = glam_nnz(_active_20833, __active_20833_nnz_count_20859, 0)
                __active_20833_stored_20867 = glam_nnz(_active_20833, __active_20833_nnz_count_20859, 1)
                __active_20833_nnz_count_20859 = glam_release!(__active_20833_nnz_count_20859, glam_args)
                __active_20833_size_20868 = glam_size(_active_20833, 0)
                __active_20833_size_20869 = glam_size(_active_20833, 1)
                __active_20833_use_dense_20860 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                __active_20833_to_sparse_20870 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__active_20833_alt_20855, __active_20833_to_sparse_20870, __active_20833_use_dense_20860, _D_new_alt_20838, _D_prev_20832, _active_20833, D, D_new, G, ) = kernel_dae6056f515849e5b402047615d3e1d4(__active_20833_stored_20866, __active_20833_stored_20867, __active_20833_size_20868, __active_20833_size_20869, __active_20833_alt_20855, _D_new_alt_20838, _D_prev_20832, _active_20833, D, D_new, G, __active_20833_use_dense_20860, __active_20833_to_sparse_20870)
                __active_20833_size_20868 = glam_release!(__active_20833_size_20868, glam_args)
                __active_20833_size_20869 = glam_release!(__active_20833_size_20869, glam_args)
                __active_20833_stored_20866 = glam_release!(__active_20833_stored_20866, glam_args)
                __active_20833_stored_20867 = glam_release!(__active_20833_stored_20867, glam_args)
                if __active_20833_to_sparse_20870[]
                    __active_20833_to_sparse_20870 = glam_release!(__active_20833_to_sparse_20870, glam_args)
                    __active_20833_alt_20855 = glam_release!(__active_20833_alt_20855, glam_args)
                    __active_20833_alt_20855 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_active_20833, 0), finch_size(_active_20833, 1), ))
                    (__active_20833_alt_20855, __active_20833_use_dense_20860, _D_new_alt_20838, _D_prev_20832, _active_20833, D, D_new, G, ) = kernel_8603ced7b3624b48b3e1974c90eeb0dc(_active_20833, __active_20833_use_dense_20860, _D_new_alt_20838, _D_prev_20832, D, D_new, G, __active_20833_alt_20855, finch_size(_active_20833, 0), finch_size(_active_20833, 1))
                else
                    __active_20833_to_sparse_20870 = glam_release!(__active_20833_to_sparse_20870, glam_args)
                end
            else
                __active_20833_alt_20855 = glam_release!(__active_20833_alt_20855, glam_args)
                __active_20833_alt_20855 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_D_prev_20832, 0), finch_size(_D_prev_20832, 1), ))
                (__active_20833_alt_20855, __active_20833_use_dense_20860, _D_new_alt_20838, _D_prev_20832, _active_20833, D, D_new, G, ) = kernel_dbd98afc066344c1981cd17a8f6db553(_D_prev_20832, D, __active_20833_use_dense_20860, _D_new_alt_20838, _active_20833, D_new, G, __active_20833_alt_20855, finch_size(_D_prev_20832, 0), finch_size(_D_prev_20832, 1))
            end
            __active_20833_in_dense_20858 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__active_20833_alt_20855, __active_20833_in_dense_20858, __active_20833_use_dense_20860, _D_new_alt_20838, _D_prev_20832, _active_20833, D, D_new, G, ) = kernel_d954c3707e1a4b07ac51c82b7164f256(__active_20833_use_dense_20860, __active_20833_alt_20855, _D_new_alt_20838, _D_prev_20832, _active_20833, D, D_new, G, __active_20833_in_dense_20858)
            if __active_20833_use_dense_20860[]
                __active_20833_use_dense_20860 = glam_release!(__active_20833_use_dense_20860, glam_args)
                (__active_20833_alt_20855, __active_20833_in_dense_20858, _D_new_alt_20838, _D_prev_20832, _active_20833, D, D_new, G, ) = kernel_467c012136514897abda85a4ac5527e4(_active_20833, D, _D_prev_20832, __active_20833_alt_20855, __active_20833_in_dense_20858, _D_new_alt_20838, D_new, G, finch_size(_active_20833, 0), finch_size(_active_20833, 1))
                _D_new_size_20844 = glam_size(D_new, 0)
                _D_new_size_20845 = glam_size(D_new, 1)
                __D_new_alt_20838_size_20846 = glam_size(_D_new_alt_20838, 0)
                __D_new_alt_20838_size_20847 = glam_size(_D_new_alt_20838, 1)
                _D_new_est_20848 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _D_new_use_dense_20843 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__active_20833_alt_20855, __active_20833_in_dense_20858, _D_new_alt_20838, _D_new_use_dense_20843, _D_prev_20832, _active_20833, D, D_new, G, ) = kernel_d07ccea19a9f49bc99f2cf9c8c7d9fee(__D_new_alt_20838_size_20846, __D_new_alt_20838_size_20847, _D_new_size_20844, _D_new_size_20845, __active_20833_alt_20855, __active_20833_in_dense_20858, _D_new_alt_20838, _D_prev_20832, _active_20833, D, D_new, G, _D_new_est_20848, _D_new_use_dense_20843)
                __D_new_alt_20838_size_20846 = glam_release!(__D_new_alt_20838_size_20846, glam_args)
                __D_new_alt_20838_size_20847 = glam_release!(__D_new_alt_20838_size_20847, glam_args)
                _D_new_est_20848 = glam_release!(_D_new_est_20848, glam_args)
                _D_new_size_20844 = glam_release!(_D_new_size_20844, glam_args)
                _D_new_size_20845 = glam_release!(_D_new_size_20845, glam_args)
                if _D_new_use_dense_20843[]
                    D_new = glam_release!(D_new, glam_args)
                    D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_active_20833, 0), finch_size(G, 1), ))
                    _D_new_nnz_count_20842 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __D_new_nnz_count_20842_local_21417 = Finch.Scalar{0, Int64}(0)
                    (__active_20833_alt_20855, __active_20833_in_dense_20858, _D_new_alt_20838, _D_prev_20832, _active_20833, D, D_new, G, _D_new_nnz_count_20842, ) = kernel_15dd465e3a46496591652f8698c06e45(_active_20833, D, G, __active_20833_alt_20855, __active_20833_in_dense_20858, _D_new_alt_20838, _D_prev_20832, D_new, _D_new_nnz_count_20842, __D_new_nnz_count_20842_local_21417, finch_size(_active_20833, 0), finch_size(_active_20833, 1), finch_size(G, 1))
                    __D_new_nnz_count_20842_local_21417 = glam_release!(__D_new_nnz_count_20842_local_21417, glam_args)
                    _D_new_use_dense_20843 = glam_release!(_D_new_use_dense_20843, glam_args)
                    _D_new_stored_20849 = glam_nnz(D_new, _D_new_nnz_count_20842, 0)
                    _D_new_stored_20850 = glam_nnz(D_new, _D_new_nnz_count_20842, 1)
                    _D_new_nnz_count_20842 = glam_release!(_D_new_nnz_count_20842, glam_args)
                    _D_new_size_20851 = glam_size(D_new, 0)
                    _D_new_size_20852 = glam_size(D_new, 1)
                    _D_new_use_dense_20843 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    _D_new_to_sparse_20853 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__active_20833_alt_20855, __active_20833_in_dense_20858, _D_new_alt_20838, _D_new_to_sparse_20853, _D_new_use_dense_20843, _D_prev_20832, _active_20833, D, D_new, G, ) = kernel_c1c1cbe9d2d84b9490131af8c8bf1dce(_D_new_stored_20849, _D_new_stored_20850, _D_new_size_20851, _D_new_size_20852, __active_20833_alt_20855, __active_20833_in_dense_20858, _D_new_alt_20838, _D_prev_20832, _active_20833, D, D_new, G, _D_new_use_dense_20843, _D_new_to_sparse_20853)
                    _D_new_size_20851 = glam_release!(_D_new_size_20851, glam_args)
                    _D_new_size_20852 = glam_release!(_D_new_size_20852, glam_args)
                    _D_new_stored_20849 = glam_release!(_D_new_stored_20849, glam_args)
                    _D_new_stored_20850 = glam_release!(_D_new_stored_20850, glam_args)
                    if _D_new_to_sparse_20853[]
                        _D_new_to_sparse_20853 = glam_release!(_D_new_to_sparse_20853, glam_args)
                        _D_new_alt_20838 = glam_release!(_D_new_alt_20838, glam_args)
                        _D_new_alt_20838 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D_new, 0), finch_size(D_new, 1), ))
                        (__active_20833_alt_20855, __active_20833_in_dense_20858, _D_new_alt_20838, _D_new_use_dense_20843, _D_prev_20832, _active_20833, D, D_new, G, ) = kernel_53c83be71512435ca115695deeea0689(D_new, __active_20833_alt_20855, __active_20833_in_dense_20858, _D_new_use_dense_20843, _D_prev_20832, _active_20833, D, G, _D_new_alt_20838, finch_size(D_new, 0), finch_size(D_new, 1))
                    else
                        _D_new_to_sparse_20853 = glam_release!(_D_new_to_sparse_20853, glam_args)
                    end
                else
                    _D_new_alt_20838 = glam_release!(_D_new_alt_20838, glam_args)
                    _D_new_alt_20838 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_active_20833, 0), finch_size(G, 1), ))
                    (__active_20833_alt_20855, __active_20833_in_dense_20858, _D_new_alt_20838, _D_new_use_dense_20843, _D_prev_20832, _active_20833, D, D_new, G, ) = kernel_68d6111685334d929132e89b27f696f9(_active_20833, D, G, __active_20833_alt_20855, __active_20833_in_dense_20858, _D_new_use_dense_20843, _D_prev_20832, D_new, _D_new_alt_20838, finch_size(_active_20833, 0), finch_size(_active_20833, 1), finch_size(G, 1))
                end
            else
                __active_20833_use_dense_20860 = glam_release!(__active_20833_use_dense_20860, glam_args)
                (__active_20833_alt_20855, __active_20833_in_dense_20858, _D_new_alt_20838, _D_prev_20832, _active_20833, D, D_new, G, ) = kernel_b6288e58f729419aa7ba8853da763d5a(__active_20833_alt_20855, D, _D_prev_20832, __active_20833_in_dense_20858, _D_new_alt_20838, _active_20833, D_new, G, finch_size(__active_20833_alt_20855, 0), finch_size(__active_20833_alt_20855, 1))
                _D_new_size_20844 = glam_size(D_new, 0)
                _D_new_size_20845 = glam_size(D_new, 1)
                __D_new_alt_20838_size_20846 = glam_size(_D_new_alt_20838, 0)
                __D_new_alt_20838_size_20847 = glam_size(_D_new_alt_20838, 1)
                _D_new_est_20848 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _D_new_use_dense_20843 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__active_20833_alt_20855, __active_20833_in_dense_20858, _D_new_alt_20838, _D_new_use_dense_20843, _D_prev_20832, _active_20833, D, D_new, G, ) = kernel_d07ccea19a9f49bc99f2cf9c8c7d9fee(__D_new_alt_20838_size_20846, __D_new_alt_20838_size_20847, _D_new_size_20844, _D_new_size_20845, __active_20833_alt_20855, __active_20833_in_dense_20858, _D_new_alt_20838, _D_prev_20832, _active_20833, D, D_new, G, _D_new_est_20848, _D_new_use_dense_20843)
                __D_new_alt_20838_size_20846 = glam_release!(__D_new_alt_20838_size_20846, glam_args)
                __D_new_alt_20838_size_20847 = glam_release!(__D_new_alt_20838_size_20847, glam_args)
                _D_new_est_20848 = glam_release!(_D_new_est_20848, glam_args)
                _D_new_size_20844 = glam_release!(_D_new_size_20844, glam_args)
                _D_new_size_20845 = glam_release!(_D_new_size_20845, glam_args)
                if _D_new_use_dense_20843[]
                    D_new = glam_release!(D_new, glam_args)
                    D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_20833_alt_20855, 0), finch_size(G, 1), ))
                    _D_new_nnz_count_20842 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __D_new_nnz_count_20842_local_21610 = Finch.Scalar{0, Int64}(0)
                    (__active_20833_alt_20855, __active_20833_in_dense_20858, _D_new_alt_20838, _D_prev_20832, _active_20833, D, D_new, G, _D_new_nnz_count_20842, ) = kernel_2efb2b17b354408f92fc52e1689aa0fe(__active_20833_alt_20855, D, G, __active_20833_in_dense_20858, _D_new_alt_20838, _D_prev_20832, _active_20833, D_new, _D_new_nnz_count_20842, __D_new_nnz_count_20842_local_21610, finch_size(__active_20833_alt_20855, 0), finch_size(__active_20833_alt_20855, 1), finch_size(G, 1))
                    __D_new_nnz_count_20842_local_21610 = glam_release!(__D_new_nnz_count_20842_local_21610, glam_args)
                    _D_new_use_dense_20843 = glam_release!(_D_new_use_dense_20843, glam_args)
                    _D_new_stored_20849 = glam_nnz(D_new, _D_new_nnz_count_20842, 0)
                    _D_new_stored_20850 = glam_nnz(D_new, _D_new_nnz_count_20842, 1)
                    _D_new_nnz_count_20842 = glam_release!(_D_new_nnz_count_20842, glam_args)
                    _D_new_size_20851 = glam_size(D_new, 0)
                    _D_new_size_20852 = glam_size(D_new, 1)
                    _D_new_use_dense_20843 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    _D_new_to_sparse_20853 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__active_20833_alt_20855, __active_20833_in_dense_20858, _D_new_alt_20838, _D_new_to_sparse_20853, _D_new_use_dense_20843, _D_prev_20832, _active_20833, D, D_new, G, ) = kernel_c1c1cbe9d2d84b9490131af8c8bf1dce(_D_new_stored_20849, _D_new_stored_20850, _D_new_size_20851, _D_new_size_20852, __active_20833_alt_20855, __active_20833_in_dense_20858, _D_new_alt_20838, _D_prev_20832, _active_20833, D, D_new, G, _D_new_use_dense_20843, _D_new_to_sparse_20853)
                    _D_new_size_20851 = glam_release!(_D_new_size_20851, glam_args)
                    _D_new_size_20852 = glam_release!(_D_new_size_20852, glam_args)
                    _D_new_stored_20849 = glam_release!(_D_new_stored_20849, glam_args)
                    _D_new_stored_20850 = glam_release!(_D_new_stored_20850, glam_args)
                    if _D_new_to_sparse_20853[]
                        _D_new_to_sparse_20853 = glam_release!(_D_new_to_sparse_20853, glam_args)
                        _D_new_alt_20838 = glam_release!(_D_new_alt_20838, glam_args)
                        _D_new_alt_20838 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D_new, 0), finch_size(D_new, 1), ))
                        (__active_20833_alt_20855, __active_20833_in_dense_20858, _D_new_alt_20838, _D_new_use_dense_20843, _D_prev_20832, _active_20833, D, D_new, G, ) = kernel_53c83be71512435ca115695deeea0689(D_new, __active_20833_alt_20855, __active_20833_in_dense_20858, _D_new_use_dense_20843, _D_prev_20832, _active_20833, D, G, _D_new_alt_20838, finch_size(D_new, 0), finch_size(D_new, 1))
                    else
                        _D_new_to_sparse_20853 = glam_release!(_D_new_to_sparse_20853, glam_args)
                    end
                else
                    _D_new_alt_20838 = glam_release!(_D_new_alt_20838, glam_args)
                    _D_new_alt_20838 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__active_20833_alt_20855, 0), finch_size(G, 1), ))
                    (__active_20833_alt_20855, __active_20833_in_dense_20858, _D_new_alt_20838, _D_new_use_dense_20843, _D_prev_20832, _active_20833, D, D_new, G, ) = kernel_e5f043efc4594678ae93d169edb94f61(__active_20833_alt_20855, D, G, __active_20833_in_dense_20858, _D_new_use_dense_20843, _D_prev_20832, _active_20833, D_new, _D_new_alt_20838, finch_size(__active_20833_alt_20855, 0), finch_size(__active_20833_alt_20855, 1), finch_size(G, 1))
                end
            end
            _D_new_in_dense_20841 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__active_20833_alt_20855, __active_20833_in_dense_20858, _D_new_alt_20838, _D_new_in_dense_20841, _D_new_use_dense_20843, _D_prev_20832, _active_20833, D, D_new, G, ) = kernel_eedec36e2cf54e228fcf9fb94a65b82e(_D_new_use_dense_20843, __active_20833_alt_20855, __active_20833_in_dense_20858, _D_new_alt_20838, _D_prev_20832, _active_20833, D, D_new, G, _D_new_in_dense_20841)
            if _D_new_use_dense_20843[]
                _D_new_use_dense_20843 = glam_release!(_D_new_use_dense_20843, glam_args)
                (__active_20833_alt_20855, __active_20833_in_dense_20858, _D_new_alt_20838, _D_new_in_dense_20841, _D_prev_20832, _active_20833, D, D_new, G, ) = kernel_292e67a9206643d7bba38f3fb3576c74(D, D_new, __active_20833_alt_20855, __active_20833_in_dense_20858, _D_new_alt_20838, _D_new_in_dense_20841, _D_prev_20832, _active_20833, G, finch_size(D, 0), finch_size(D, 1))
            else
                _D_new_use_dense_20843 = glam_release!(_D_new_use_dense_20843, glam_args)
                (__active_20833_alt_20855, __active_20833_in_dense_20858, _D_new_alt_20838, _D_new_in_dense_20841, _D_prev_20832, _active_20833, D, D_new, G, ) = kernel_0ed127ff33e1462fbabfd4962d794f9a(D, _D_new_alt_20838, __active_20833_alt_20855, __active_20833_in_dense_20858, _D_new_in_dense_20841, _D_prev_20832, _active_20833, D_new, G, finch_size(D, 0), finch_size(D, 1))
            end
            _changed_20828 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            __changed_20828_local_21828 = Finch.Scalar{false, Bool}(false)
            (__active_20833_alt_20855, __active_20833_in_dense_20858, _D_new_alt_20838, _D_new_in_dense_20841, _D_prev_20832, _active_20833, _changed_20828, D, D_new, G, ) = kernel_39028659ea9f4aa98e4231f4a563d5c8(D, _D_prev_20832, __active_20833_alt_20855, __active_20833_in_dense_20858, _D_new_alt_20838, _D_new_in_dense_20841, _active_20833, D_new, G, _changed_20828, __changed_20828_local_21828, finch_size(D, 0), finch_size(D, 1))
            __changed_20828_local_21828 = glam_release!(__changed_20828_local_21828, glam_args)
        end
        _changed_20828 = glam_release!(_changed_20828, glam_args)
        _D_new_in_alt_20854 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (__active_20833_in_dense_20858, _D_new_in_alt_20854, D, ) = kernel_1d17e6d3ef7442adbec5e08175f5458e(_D_new_in_dense_20841, __active_20833_in_dense_20858, D, _D_new_in_alt_20854)
        __active_20833_alt_20855 = glam_release!(__active_20833_alt_20855, glam_args)
        _D_new_alt_20838 = glam_release!(_D_new_alt_20838, glam_args)
        _D_new_in_dense_20841 = glam_release!(_D_new_in_dense_20841, glam_args)
        _D_prev_20832 = glam_release!(_D_prev_20832, glam_args)
        _active_20833 = glam_release!(_active_20833, glam_args)
        D_new = glam_release!(D_new, glam_args)
        if _D_new_in_alt_20854[]
            _D_new_in_alt_20854 = glam_release!(_D_new_in_alt_20854, glam_args)
        else
            _D_new_in_alt_20854 = glam_release!(_D_new_in_alt_20854, glam_args)
        end
        __active_20833_in_alt_20871 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (__active_20833_in_alt_20871, D, ) = kernel_2fc0e3da9c3a4369b1c328be7f8da7ed(__active_20833_in_dense_20858, D, __active_20833_in_alt_20871)
        __active_20833_in_dense_20858 = glam_release!(__active_20833_in_dense_20858, glam_args)
        if __active_20833_in_alt_20871[]
            __active_20833_in_alt_20871 = glam_release!(__active_20833_in_alt_20871, glam_args)
        else
            __active_20833_in_alt_20871 = glam_release!(__active_20833_in_alt_20871, glam_args)
        end
        break
    end
    _changed_20828 = glam_release!(_changed_20828, glam_args)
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
