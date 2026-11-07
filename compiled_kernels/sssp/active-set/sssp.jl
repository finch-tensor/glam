module Glam_sssp

using Finch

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

# The positions lvl stores per position of the level above it.
glam_child_positions(lvl::Finch.DenseLevel) = lvl.shape

function glam_child_positions(
    lvl::Union{Finch.SparseListLevel, Finch.SparseByteMapLevel, Finch.SparseHashLevel},
)
    ptr = lvl.ptr
    return (ptr[end] - ptr[1]) / (length(ptr) - 1)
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

# block kernel 0
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), source :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#12359 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#12359, G, source
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_f6e2a64a29684ba4a5f6fad7e064d0a8(v0,v1,v2)
        v2[] := finch_size(v0,0)
        return v2,v0,v1
    end
end)

# block kernel 1
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), source :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#12378 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #changed#12378, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_642eb23c38964d479afd4eaf89e26762(v0,v1,v2,v3)
        v0 .= Inf
        v0[identity(v1[] + 1)] := 0.0
        v3[] := true
        return v3,v0,v2
    end
end)

# block kernel 2
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#12361 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #init_arg#12363 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_prev#12361, #init_arg#12363, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = 1
    Finch.@finch_kernel function kernel_da2a5b4f4ec34bdab2f56aa76e7431cf(v0,v1,v2,v3,v4)
        v2 .= Inf
        for v8 = 1:v4
            v2[v8] <<Finch.initwrite(Inf)>>= v0[v8]
        end
        v3[] := finch_size(v0,0)
        return v2,v3,v0,v1
    end
end)

# block kernel 3
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#12362 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#12361 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #init_arg#12365 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_prev#12361, #active#12362, #init_arg#12365, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = 1
        v8 = 1
        v11 = 1
    Finch.@finch_kernel function kernel_309fdead5cb04ebd999ba1761b820d0e(v0,v1,v2,v3,v4,v5,v6,v8,v11)
        v4 .= Inf
        for v12 = 1:v6
            if !isequal(v0[v12],Inf)
                for v13 = 1:v8
                    v4[v13] <<min>>= (v0[v12] + v1[v13,v12])
                end
            end
        end
        for v14 = 1:v11
            v0[v14] <<min>>= v4[v14]
        end
        v5[] := finch_size(v2,0)
        return v3,v2,v5,v0,v1
    end
end)

# block kernel 4
# arguments: ##active#12362_alt#12364 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#12361 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#12362 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#12362_in_dense#12366 :: FiberTensorFType(ElementLevelFType(fv=False)), #changed#12371 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#12362_alt#12364, ##active#12362_in_dense#12366, #D_prev#12361, #active#12362, #changed#12371, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_bd123630368945a39435d5a11d3083f3(v0,v1,v2,v3,v4,v5,v6)
        v5[] := true
        v6[] := true
        return v0,v5,v1,v2,v6,v3,v4
    end
end)

# block kernel 5
# arguments: #D_prev#12361 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#12362_alt#12364 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #active#12362 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#12361_prev#12372 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#12362_est#12368 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#12362_use_dense#12367 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_prev#12361_prev#12372, ##active#12362_alt#12364, ##active#12362_use_dense#12367, #D_prev#12361, #active#12362, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = 1
    Finch.@finch_kernel function kernel_fb2fb1c30a764592b5f82d87741468a0(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v5 .= Inf
        for v15 = 1:v8
            v5[v15] <<Finch.initwrite(Inf)>>= v0[v15]
        end
        v6[] := min(finch_size(v1,0),finch_size(v2,0))
        v7[] := (v6[] > (0.1 * finch_size(v2,0)))
        return v5,v1,v7,v0,v2,v3,v4
    end
end)

# block kernel 6
# arguments: #D_prev#12361 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_prev#12361_prev#12372 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#12362_alt#12364 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#12362_use_dense#12367 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#12362 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_prev#12361_prev#12372, ##active#12362_alt#12364, ##active#12362_use_dense#12367, #D_prev#12361, #active#12362, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = 1
    Finch.@finch_kernel function kernel_50ee01a4408e4c40a37b2f078ea3d2aa(v0,v1,v2,v3,v4,v5,v6,v7)
        v6 .= Inf
        for v14 = 1:v7
            v6[v14] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v14],v1[v14]),v1[v14],Inf)
        end
        return v2,v3,v4,v0,v6,v1,v5
    end
end)

# block kernel 7
# arguments: #D_prev#12361 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_prev#12361_prev#12372 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#12362 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#12362_alt#12364 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_prev#12361_prev#12372, ##active#12362_alt#12364, #D_prev#12361, #active#12362, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = 1
    Finch.@finch_kernel function kernel_42b8a5f3a9cc4bfca2f8b53bd73b63a8(v0,v1,v2,v3,v4,v5,v6)
        v5 .= Inf
        for v13 = 1:v6
            if !isequal(ifelse(!isequal(v0[v13],v1[v13]),v1[v13],Inf),Inf)
                v5[v13] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v13],v1[v13]),v1[v13],Inf)
            end
        end
        return v2,v5,v0,v3,v1,v4
    end
end)

# block kernel 8
# arguments: ##active#12362_stored#12369 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#12362_alt#12364 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_prev#12361_prev#12372 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#12361 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#12362 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#12362_use_dense#12367 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_prev#12361_prev#12372, ##active#12362_alt#12364, ##active#12362_use_dense#12367, #D_prev#12361, #active#12362, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_1274d92bf41647bb9f3f4624cec6b26d(v0,v1,v2,v3,v4,v5,v6,v7)
        v7[] := (v0[] > (0.1 * finch_size(v1,0)))
        return v2,v1,v7,v3,v4,v5,v6
    end
end)

# block kernel 9
# arguments: ##active#12362_alt#12364 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_prev#12361_prev#12372 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#12362_use_dense#12367 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#12361 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#12362 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_prev#12361_prev#12372, ##active#12362_alt#12364, ##active#12362_use_dense#12367, #D_prev#12361, #active#12362, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = 1
    Finch.@finch_kernel function kernel_c8fef35d6ade4e6e89b65c839856e572(v0,v1,v2,v3,v4,v5,v6,v7)
        v6 .= Inf
        for v14 = 1:v7
            v6[v14] <<Finch.initwrite(Inf)>>= v0[v14]
        end
        return v1,v0,v2,v3,v6,v4,v5
    end
end)

# block kernel 10
# arguments: ##active#12362_use_dense#12367 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#12361_prev#12372 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#12362_alt#12364 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#12361 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#12362 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#12362_in_dense#12366 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_prev#12361_prev#12372, ##active#12362_alt#12364, ##active#12362_in_dense#12366, ##active#12362_use_dense#12367, #D_prev#12361, #active#12362, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_ae9d9c0322684f2dbee3487084dd11ea(v0,v1,v2,v3,v4,v5,v6,v7)
        v7 .= false
        v7[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v7,v0,v3,v4,v5,v6
    end
end)

# block kernel 11
# arguments: #active#12362 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#12361 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#12361_prev#12372 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#12362_alt#12364 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#12362_in_dense#12366 :: FiberTensorFType(ElementLevelFType(fv=False)), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_prev#12361_prev#12372, ##active#12362_alt#12364, ##active#12362_in_dense#12366, #D_prev#12361, #active#12362, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_7598afb2f515426fb318bb91130ef351(v0,v1,v2,v3,v4,v5,v6,v7,v8,v12)
        for v16 = 1:v8
            if !isequal(v0[v16],Inf)
                v2[v16] := v1[v16]
            end
        end
        v7 .= Inf
        for v17 = 1:v8
            if !isequal(v0[v17],Inf)
                for v18 = 1:v12
                    v7[v18] <<min>>= (v0[v17] + v3[v18,v17])
                end
            end
        end
        return v4,v5,v6,v2,v0,v1,v7,v3
    end
end)

# block kernel 12
# arguments: ##active#12362_alt#12364 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#12361 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#12361_prev#12372 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#12362_in_dense#12366 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#12362 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_prev#12361_prev#12372, ##active#12362_alt#12364, ##active#12362_in_dense#12366, #D_prev#12361, #active#12362, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_cbb2c3f646b94ef8b9249fc973930ef6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v12)
        for v16 = 1:v8
            if !isequal(v0[v16],Inf)
                v2[v16] := v1[v16]
            end
        end
        v7 .= Inf
        for v17 = 1:v8
            if !isequal(v0[v17],Inf)
                for v18 = 1:v12
                    v7[v18] <<min>>= (v0[v17] + v3[v18,v17])
                end
            end
        end
        return v4,v0,v5,v2,v6,v1,v7,v3
    end
end)

# block kernel 13
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#12361 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_prev#12361_prev#12372 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#12362_alt#12364 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#12362_in_dense#12366 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#12362 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#12361_changed#12374 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_changed#12377 :: FiberTensorFType(ElementLevelFType(fv=False)), #changed#12371 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#12362_alt#12364, ##active#12362_in_dense#12366, #D_prev#12361, #active#12362, #changed#12371, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = 1
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_01446eb589124ee893c5f62e0b289051(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        for v19 = 1:v12
            v0[v19] <<min>>= v1[v19]
        end
        v8 .= false
        for v20 = 1:v13
            v8[] |= !isequal(v2[v20],v3[v20])
        end
        v9 .= false
        for v21 = 1:v11
            v9[] |= !isequal(v0[v21],v2[v21])
        end
        v10[] := Finch.or(v8[],v9[])
        return v4,v5,v2,v6,v10,v0,v7
    end
end)

# block kernel 14
# arguments: ##active#12362_in_dense#12366 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#12362_in_alt#12370 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#12362_in_alt#12370, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_689e83b58ec44a5f9162ba8dad492504(v0,v1,v2)
        v2 .= false
        v2[] <<Finch.initwrite(false)>>= !(v0[])
        return v2,v1
    end
end)

glam_alloc_1() = Finch.Tensor(Finch.ElementLevel(0, Vector{Int64}(undef, 1)))
const GLAM_POOL_1 = glam_pool(typeof(glam_alloc_1()))
glam_alloc_2() = Finch.Tensor(Finch.ElementLevel(false, Vector{Bool}(undef, 1)))
const GLAM_POOL_2 = glam_pool(typeof(glam_alloc_2()))
glam_alloc_3(d1) = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Vector{Float64}(undef, d1)), d1))
const GLAM_POOL_3 = glam_pool(typeof(glam_alloc_3(1)))
glam_alloc_4(d1) = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Vector{Float64}(undef, d1)), d1, Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, d1), Finch.PlusOneVector(Int64[])))
const GLAM_POOL_4 = glam_pool(typeof(glam_alloc_4(1)))

function sssp(G, source)
    local _init_arg_12359, D, _changed_12378, _D_prev_12361, _init_arg_12363, _active_12362, D_new, _init_arg_12365, __active_12362_alt_12364, __active_12362_in_dense_12366, _changed_12371, __D_prev_12361_prev_12372, __active_12362_est_12368, __active_12362_use_dense_12367, __active_12362_stored_12369, __D_prev_12361_changed_12374, _D_changed_12377, __active_12362_in_alt_12370
    glam_args = (G, source, )
    _init_arg_12359 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_12359, G, source, ) = kernel_f6e2a64a29684ba4a5f6fad7e064d0a8(G, source, _init_arg_12359)
    D = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_12359[]))), Int(_init_arg_12359[])))
    _init_arg_12359 = glam_release!(_init_arg_12359, glam_args)
    _changed_12378 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    (_changed_12378, D, G, ) = kernel_642eb23c38964d479afd4eaf89e26762(D, source, G, _changed_12378)
    while _changed_12378[]
        _changed_12378 = glam_release!(_changed_12378, glam_args)
        _D_prev_12361 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(D, 0), ))
        _init_arg_12363 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (_D_prev_12361, _init_arg_12363, D, G, ) = kernel_da2a5b4f4ec34bdab2f56aa76e7431cf(D, G, _D_prev_12361, _init_arg_12363, finch_size(D, 0))
        _active_12362 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_12363[]))), Int(_init_arg_12363[])))
        _init_arg_12363 = glam_release!(_init_arg_12363, glam_args)
        D_new = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(D, 0), ))
        _init_arg_12365 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (_D_prev_12361, _active_12362, _init_arg_12365, D, G, ) = kernel_309fdead5cb04ebd999ba1761b820d0e(D, G, _active_12362, _D_prev_12361, D_new, _init_arg_12365, finch_size(D, 0), finch_size(G, 1), finch_size(D_new, 0))
        D_new = glam_release!(D_new, glam_args)
        __active_12362_alt_12364 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_12365[]))), Int(_init_arg_12365[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_12365[])), Finch.PlusOneVector(Int64[])))
        _init_arg_12365 = glam_release!(_init_arg_12365, glam_args)
        __active_12362_in_dense_12366 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _changed_12371 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (__active_12362_alt_12364, __active_12362_in_dense_12366, _D_prev_12361, _active_12362, _changed_12371, D, G, ) = kernel_bd123630368945a39435d5a11d3083f3(__active_12362_alt_12364, _D_prev_12361, _active_12362, D, G, __active_12362_in_dense_12366, _changed_12371)
        while _changed_12371[]
            _changed_12371 = glam_release!(_changed_12371, glam_args)
            __D_prev_12361_prev_12372 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_D_prev_12361, 0), ))
            __active_12362_est_12368 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            __active_12362_use_dense_12367 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__D_prev_12361_prev_12372, __active_12362_alt_12364, __active_12362_use_dense_12367, _D_prev_12361, _active_12362, D, G, ) = kernel_fb2fb1c30a764592b5f82d87741468a0(_D_prev_12361, __active_12362_alt_12364, _active_12362, D, G, __D_prev_12361_prev_12372, __active_12362_est_12368, __active_12362_use_dense_12367, finch_size(_D_prev_12361, 0))
            __active_12362_est_12368 = glam_release!(__active_12362_est_12368, glam_args)
            __active_12362_in_dense_12366 = glam_release!(__active_12362_in_dense_12366, glam_args)
            if __active_12362_use_dense_12367[]
                _active_12362 = glam_release!(_active_12362, glam_args)
                _active_12362 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_D_prev_12361, 0), ))
                (__D_prev_12361_prev_12372, __active_12362_alt_12364, __active_12362_use_dense_12367, _D_prev_12361, _active_12362, D, G, ) = kernel_50ee01a4408e4c40a37b2f078ea3d2aa(_D_prev_12361, D, __D_prev_12361_prev_12372, __active_12362_alt_12364, __active_12362_use_dense_12367, G, _active_12362, finch_size(_D_prev_12361, 0))
            else
                __active_12362_alt_12364 = glam_release!(__active_12362_alt_12364, glam_args)
                __active_12362_alt_12364 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_D_prev_12361, 0), ))
                (__D_prev_12361_prev_12372, __active_12362_alt_12364, _D_prev_12361, _active_12362, D, G, ) = kernel_42b8a5f3a9cc4bfca2f8b53bd73b63a8(_D_prev_12361, D, __D_prev_12361_prev_12372, _active_12362, G, __active_12362_alt_12364, finch_size(_D_prev_12361, 0))
                __active_12362_use_dense_12367 = glam_release!(__active_12362_use_dense_12367, glam_args)
                __active_12362_stored_12369 = glam_dimension_size(__active_12362_alt_12364, 0)
                __active_12362_use_dense_12367 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__D_prev_12361_prev_12372, __active_12362_alt_12364, __active_12362_use_dense_12367, _D_prev_12361, _active_12362, D, G, ) = kernel_1274d92bf41647bb9f3f4624cec6b26d(__active_12362_stored_12369, __active_12362_alt_12364, __D_prev_12361_prev_12372, _D_prev_12361, _active_12362, D, G, __active_12362_use_dense_12367)
                __active_12362_stored_12369 = glam_release!(__active_12362_stored_12369, glam_args)
                if __active_12362_use_dense_12367[]
                    _active_12362 = glam_release!(_active_12362, glam_args)
                    _active_12362 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(__active_12362_alt_12364, 0), ))
                    (__D_prev_12361_prev_12372, __active_12362_alt_12364, __active_12362_use_dense_12367, _D_prev_12361, _active_12362, D, G, ) = kernel_c8fef35d6ade4e6e89b65c839856e572(__active_12362_alt_12364, __D_prev_12361_prev_12372, __active_12362_use_dense_12367, _D_prev_12361, D, G, _active_12362, finch_size(__active_12362_alt_12364, 0))
                end
            end
            __active_12362_in_dense_12366 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__D_prev_12361_prev_12372, __active_12362_alt_12364, __active_12362_in_dense_12366, __active_12362_use_dense_12367, _D_prev_12361, _active_12362, D, G, ) = kernel_ae9d9c0322684f2dbee3487084dd11ea(__active_12362_use_dense_12367, __D_prev_12361_prev_12372, __active_12362_alt_12364, _D_prev_12361, _active_12362, D, G, __active_12362_in_dense_12366)
            if __active_12362_use_dense_12367[]
                __active_12362_use_dense_12367 = glam_release!(__active_12362_use_dense_12367, glam_args)
                D_new = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(G, 1), ))
                (__D_prev_12361_prev_12372, __active_12362_alt_12364, __active_12362_in_dense_12366, _D_prev_12361, _active_12362, D, D_new, G, ) = kernel_7598afb2f515426fb318bb91130ef351(_active_12362, D, _D_prev_12361, G, __D_prev_12361_prev_12372, __active_12362_alt_12364, __active_12362_in_dense_12366, D_new, finch_size(_active_12362, 0), finch_size(G, 1))
            else
                __active_12362_use_dense_12367 = glam_release!(__active_12362_use_dense_12367, glam_args)
                D_new = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(G, 1), ))
                (__D_prev_12361_prev_12372, __active_12362_alt_12364, __active_12362_in_dense_12366, _D_prev_12361, _active_12362, D, D_new, G, ) = kernel_cbb2c3f646b94ef8b9249fc973930ef6(__active_12362_alt_12364, D, _D_prev_12361, G, __D_prev_12361_prev_12372, __active_12362_in_dense_12366, _active_12362, D_new, finch_size(__active_12362_alt_12364, 0), finch_size(G, 1))
            end
            __D_prev_12361_changed_12374 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            _D_changed_12377 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            _changed_12371 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__active_12362_alt_12364, __active_12362_in_dense_12366, _D_prev_12361, _active_12362, _changed_12371, D, G, ) = kernel_01446eb589124ee893c5f62e0b289051(D, D_new, _D_prev_12361, __D_prev_12361_prev_12372, __active_12362_alt_12364, __active_12362_in_dense_12366, _active_12362, G, __D_prev_12361_changed_12374, _D_changed_12377, _changed_12371, finch_size(D, 0), finch_size(D_new, 0), finch_size(_D_prev_12361, 0))
            __D_prev_12361_changed_12374 = glam_release!(__D_prev_12361_changed_12374, glam_args)
            __D_prev_12361_prev_12372 = glam_release!(__D_prev_12361_prev_12372, glam_args)
            _D_changed_12377 = glam_release!(_D_changed_12377, glam_args)
            D_new = glam_release!(D_new, glam_args)
        end
        _changed_12371 = glam_release!(_changed_12371, glam_args)
        __active_12362_in_alt_12370 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (__active_12362_in_alt_12370, D, ) = kernel_689e83b58ec44a5f9162ba8dad492504(__active_12362_in_dense_12366, D, __active_12362_in_alt_12370)
        __active_12362_alt_12364 = glam_release!(__active_12362_alt_12364, glam_args)
        __active_12362_in_dense_12366 = glam_release!(__active_12362_in_dense_12366, glam_args)
        _D_prev_12361 = glam_release!(_D_prev_12361, glam_args)
        _active_12362 = glam_release!(_active_12362, glam_args)
        if __active_12362_in_alt_12370[]
            __active_12362_in_alt_12370 = glam_release!(__active_12362_in_alt_12370, glam_args)
        else
            __active_12362_in_alt_12370 = glam_release!(__active_12362_in_alt_12370, glam_args)
        end
        break
    end
    _changed_12378 = glam_release!(_changed_12378, glam_args)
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
