module Glam_kcore_all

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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #init_arg#23719 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#23719, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_de85015b11aa40b8b876a78b04879820(v0,v1)
        v1[] := finch_size(v0,0)
        return v1,v0
    end
end)

# block kernel 1
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), k :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#23721 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#23721, G, decomp, degree, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = 1
        v8 = 1
        v10 = 1
        v11 = 1
    Finch.@finch_kernel function kernel_52cc0b5e40ac43a7b2788b3b531170ac(v0,v1,v2,v3,v4,v5,v6,v7,v8,v10,v11)
        v2 .= 0
        for v12 = 1:v7
            for v13 = 1:v8
                v2[v12] += v0[v13,v12]
            end
        end
        v3 .= false
        for v14 = 1:v10
            v3[v14] <<Finch.initwrite(false)>>= (v2[v14] > 0)
        end
        v4 .= 0
        for v15 = 1:v11
            v4[] += v3[v15]
        end
        v5[] := 0
        v6 .= false
        v6[] <<Finch.initwrite(false)>>= (v4[] > 0)
        return v6,v0,v1,v2,v5,v3,v4
    end
end)

# block kernel 2
# arguments: k :: FiberTensorFType(ElementLevelFType(fv=0)), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#23722 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#23726 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #condition#23722, #init_arg#23726, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = 1
        v11 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_ab1658bc15b14afb815cf46264b110a9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v15)
        v0[] += 1
        v6 .= false
        for v16 = 1:v10
            if !isequal(isequal(v1[v16],v0[]),false)
                v6[v16] <<Finch.initwrite(false)>>= isequal(v1[v16],v0[])
            end
        end
        v7 .= 0
        for v17 = 1:v15
            v7[] += v6[v17]
        end
        for v18 = 1:v11
            if v2[v18]
                v3[v18] := v0[]
            end
        end
        v8 .= false
        v8[] <<Finch.initwrite(false)>>= (v7[] > 0)
        v9[] := finch_size(v2,0)
        return v8,v9,v4,v3,v1,v6,v7,v0,v2,v5
    end
end)

# block kernel 3
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #condition#23722 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#23725 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0)), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_in_dense#23727 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#23735 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #condition#23722, #init_arg#23735, #remaining_alt#23725, #remaining_in_dense#23727, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_83c60be7480f4b64a6d0c1fd0f911112(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v10[] := true
        v11[] := finch_size(v0,0)
        return v1,v11,v2,v10,v3,v4,v5,v0,v6,v7,v8,v9
    end
end)

# block kernel 4
# arguments: #condition#23722 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#23734 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#23725 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#23727 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0)), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_in_dense#23736 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#23722, #frontier_alt#23734, #frontier_in_dense#23736, #remaining_alt#23725, #remaining_in_dense#23727, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_fec421e1cd964232b6cd47c1c0d86ae5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12[] := false
        return v0,v1,v12,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 5
# arguments: remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_alt#23734 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#23736 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#23725 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#23727 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_count#23713 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #frontier_alt#23734, #frontier_in_dense#23736, #remaining_alt#23725, #remaining_in_dense#23727, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_b87310fc07034e49b6e62a7c558e6f3d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12[] := (v0[] - v1[])
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 6
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#23734 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#23736 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#23725 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_est#23729 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_use_dense#23728 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier_alt#23734, #frontier_in_dense#23736, #remaining_alt#23725, #remaining_use_dense#23728, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_8ef900a411424cbbb528a37a66c6069a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v10[] := min(finch_size(v0,0),finch_size(v0,0))
        v11[] := (v10[] > (0.1 * finch_size(v0,0)))
        return v1,v2,v3,v11,v4,v5,v6,v7,v8,v0,v9
    end
end)

# block kernel 7
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#23734 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#23736 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#23725 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_use_dense#23728 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #frontier_alt#23734, #frontier_in_dense#23736, #remaining_alt#23725, #remaining_use_dense#23728, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = 1
    Finch.@finch_kernel function kernel_a443cc44fb1442a7a8f4fe46b486da08(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v12)
        for v19 = 1:v12
            v0[v19] &= !(v1[v19])
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v0,v10
    end
end)

# block kernel 8
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#23734 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#23736 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_alt#23725 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: #frontier_alt#23734, #frontier_in_dense#23736, #remaining_alt#23725, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = 1
    Finch.@finch_kernel function kernel_923ce13e414a4f94961cd245bc077e18(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v9 .= false
        for v18 = 1:v10
            if !isequal(Finch.and(v0[v18],!(v1[v18])),false)
                v9[v18] <<Finch.initwrite(false)>>= Finch.and(v0[v18],!(v1[v18]))
            end
        end
        return v1,v2,v9,v3,v4,v5,v6,v7,v0,v8
    end
end)

# block kernel 9
# arguments: #remaining_stored#23730 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #remaining_alt#23725 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#23734 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#23736 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_use_dense#23728 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier_alt#23734, #frontier_in_dense#23736, #remaining_alt#23725, #remaining_use_dense#23728, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_f4eead2e8c6d490980af9b6c72509628(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v11[] := (v0[] > (0.1 * finch_size(v1,0)))
        return v2,v3,v1,v11,v4,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 10
# arguments: #remaining_alt#23725 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#23734 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#23736 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_use_dense#23728 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: #frontier_alt#23734, #frontier_in_dense#23736, #remaining_alt#23725, #remaining_use_dense#23728, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = 1
    Finch.@finch_kernel function kernel_22ac06af7be24779a2649caa9f816fd1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v10 .= false
        for v19 = 1:v11
            v10[v19] <<Finch.initwrite(false)>>= v0[v19]
        end
        return v1,v2,v0,v3,v4,v5,v6,v7,v8,v10,v9
    end
end)

# block kernel 11
# arguments: #remaining_alt#23725 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#23734 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#23736 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_est#23731 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_use_dense#23728 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier_alt#23734, #frontier_in_dense#23736, #remaining_alt#23725, #remaining_use_dense#23728, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_9cab6cc8389b4882bb58816ddc32dddf(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v10[] := min(finch_size(v0,0),finch_size(v1,0))
        v11[] := (v10[] > (0.1 * finch_size(v1,0)))
        return v2,v3,v0,v11,v4,v5,v6,v7,v8,v1,v9
    end
end)

# block kernel 12
# arguments: #remaining_alt#23725 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#23734 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#23736 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_use_dense#23728 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: #frontier_alt#23734, #frontier_in_dense#23736, #remaining_alt#23725, #remaining_use_dense#23728, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = 1
    Finch.@finch_kernel function kernel_aca758416e8f486aa16e3ebf950755bd(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v10 .= false
        for v19 = 1:v11
            v10[v19] <<Finch.initwrite(false)>>= Finch.and(v0[v19],!(v1[v19]))
        end
        return v1,v2,v0,v3,v4,v5,v6,v7,v8,v10,v9
    end
end)

# block kernel 13
# arguments: #remaining_alt#23725 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#23734 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#23736 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #frontier_alt#23734, #frontier_in_dense#23736, #remaining_alt#23725, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = 1
    Finch.@finch_kernel function kernel_440dc4c8dc74463b95e1360be2a09c7f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v11)
        for v18 = 1:v11
            v0[v18] &= !(v1[v18])
        end
        return v1,v2,v0,v3,v4,v5,v6,v7,v8,v9
    end
end)

# block kernel 14
# arguments: #remaining_stored#23732 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #remaining_alt#23725 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#23734 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#23736 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_use_dense#23728 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier_alt#23734, #frontier_in_dense#23736, #remaining_alt#23725, #remaining_use_dense#23728, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_f4eead2e8c6d490980af9b6c72509628

# block kernel 15
# arguments: #remaining_alt#23725 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#23734 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#23736 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_use_dense#23728 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: #frontier_alt#23734, #frontier_in_dense#23736, #remaining_alt#23725, #remaining_use_dense#23728, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_22ac06af7be24779a2649caa9f816fd1

# block kernel 16
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#23734 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#23736 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#23725 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_est#23729 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_use_dense#23728 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier_alt#23734, #frontier_in_dense#23736, #remaining_alt#23725, #remaining_use_dense#23728, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_8ef900a411424cbbb528a37a66c6069a

# block kernel 17
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#23734 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#23736 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#23725 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_use_dense#23728 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #frontier_alt#23734, #frontier_in_dense#23736, #remaining_alt#23725, #remaining_use_dense#23728, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = 1
    Finch.@finch_kernel function kernel_c42c431911c142f09d961372d97094d5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v12)
        for v19 = 1:v12
            v0[v19] &= !(v1[v19])
        end
        return v2,v3,v4,v5,v6,v7,v8,v1,v9,v0,v10
    end
end)

# block kernel 18
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#23734 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#23736 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_alt#23725 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: #frontier_alt#23734, #frontier_in_dense#23736, #remaining_alt#23725, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = 1
    Finch.@finch_kernel function kernel_315ded5a4dbc435bbe4f061f7ed2a610(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v9 .= false
        for v18 = 1:v10
            if !isequal(Finch.and(v0[v18],!(v1[v18])),false)
                v9[v18] <<Finch.initwrite(false)>>= Finch.and(v0[v18],!(v1[v18]))
            end
        end
        return v2,v3,v9,v4,v5,v6,v1,v7,v0,v8
    end
end)

# block kernel 19
# arguments: #remaining_stored#23730 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #remaining_alt#23725 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#23734 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#23736 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_use_dense#23728 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier_alt#23734, #frontier_in_dense#23736, #remaining_alt#23725, #remaining_use_dense#23728, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_f4eead2e8c6d490980af9b6c72509628

# block kernel 20
# arguments: #remaining_alt#23725 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#23734 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#23736 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_use_dense#23728 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: #frontier_alt#23734, #frontier_in_dense#23736, #remaining_alt#23725, #remaining_use_dense#23728, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_22ac06af7be24779a2649caa9f816fd1

# block kernel 21
# arguments: #remaining_alt#23725 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#23734 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#23736 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_est#23731 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_use_dense#23728 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier_alt#23734, #frontier_in_dense#23736, #remaining_alt#23725, #remaining_use_dense#23728, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_9cab6cc8389b4882bb58816ddc32dddf

# block kernel 22
# arguments: #remaining_alt#23725 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#23734 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#23736 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_use_dense#23728 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: #frontier_alt#23734, #frontier_in_dense#23736, #remaining_alt#23725, #remaining_use_dense#23728, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = 1
    Finch.@finch_kernel function kernel_4b581c9c40774ef5888381b059b113ec(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v10 .= false
        for v19 = 1:v11
            v10[v19] <<Finch.initwrite(false)>>= Finch.and(v0[v19],!(v1[v19]))
        end
        return v2,v3,v0,v4,v5,v6,v7,v1,v8,v10,v9
    end
end)

# block kernel 23
# arguments: #remaining_alt#23725 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#23734 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#23736 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #frontier_alt#23734, #frontier_in_dense#23736, #remaining_alt#23725, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = 1
    Finch.@finch_kernel function kernel_aa0b847ae0a44a1d95c023fec04d70bd(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v11)
        for v18 = 1:v11
            v0[v18] &= !(v1[v18])
        end
        return v2,v3,v0,v4,v5,v6,v1,v7,v8,v9
    end
end)

# block kernel 24
# arguments: #remaining_stored#23732 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #remaining_alt#23725 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#23734 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#23736 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_use_dense#23728 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier_alt#23734, #frontier_in_dense#23736, #remaining_alt#23725, #remaining_use_dense#23728, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_f4eead2e8c6d490980af9b6c72509628

# block kernel 25
# arguments: #remaining_alt#23725 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#23734 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#23736 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_use_dense#23728 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: #frontier_alt#23734, #frontier_in_dense#23736, #remaining_alt#23725, #remaining_use_dense#23728, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_22ac06af7be24779a2649caa9f816fd1

# block kernel 26
# arguments: #remaining_use_dense#23728 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#23734 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#23736 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#23725 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_in_dense#23727 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier_alt#23734, #frontier_in_dense#23736, #remaining_alt#23725, #remaining_in_dense#23727, #remaining_use_dense#23728, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_45315dc93c2c4817aec4175bdc8f3626(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v11,v0,v4,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 27
# arguments: #frontier_alt#23734 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#23725 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#23727 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: #frontier_alt#23734, #remaining_alt#23725, #remaining_in_dense#23727, G, decomp, degree, delta, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v11 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_0535c3e663474917a576a3f5c77f0278(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13)
        v10 .= 0
        for v20 = 1:v11
            if !isequal(v0[v20],false)
                for v21 = 1:v13
                    v10[v21] += Finch.and(Finch.and(v0[v20],v1[v21,v20]),v2[v21])
                end
            end
        end
        return v0,v3,v4,v1,v5,v6,v10,v7,v8,v2,v9
    end
end)

# block kernel 28
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#23734 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#23725 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#23727 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: #frontier_alt#23734, #remaining_alt#23725, #remaining_in_dense#23727, G, decomp, degree, delta, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v11 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_55808283fbe84a1f992474a3fb953a2d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13)
        v10 .= 0
        for v20 = 1:v11
            if !isequal(v0[v20],false)
                for v21 = 1:v13
                    v10[v21] += Finch.and(Finch.and(v0[v20],v1[v21,v20]),v2[v21])
                end
            end
        end
        return v3,v4,v5,v1,v6,v7,v10,v0,v8,v2,v9
    end
end)

# block kernel 29
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_alt#23734 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#23725 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#23727 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #degree#23714 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #semiring_operand#23723 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=True)))
# produces: #frontier_alt#23734, #remaining_alt#23725, #remaining_in_dense#23727, #semiring_operand#23723, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(true, Bool[]), 1))
        v13 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_5704953ad351495e9514a6f2ae991364(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v22)
        v11 .= 0
        for v24 = 1:v13
            v11[v24] <<Finch.initwrite(0)>>= ifelse(v0[v24],(v1[v24] - v2[v24]),0)
        end
        for v25 = 1:v22
            v12[v25] := (v11[v25] <= v3[])
        end
        return v4,v5,v6,v12,v7,v8,v11,v9,v3,v0,v10
    end
end)

# block kernel 30
# arguments: #semiring_operand#23723 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=True))), #remaining_stored#23738 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#23734 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#23725 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#23727 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_est#23739 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#23737 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier_alt#23734, #frontier_use_dense#23737, #remaining_alt#23725, #remaining_in_dense#23727, #semiring_operand#23723, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(true, Bool[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_79b822c4497441ec846c2d07e67158f1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12[] := min(max(min(finch_size(v0,0),v1[]),1),finch_size(v2,0))
        v13[] := (v12[] > (0.1 * finch_size(v2,0)))
        return v2,v13,v3,v4,v0,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 31
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #semiring_operand#23723 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=True))), #frontier_use_dense#23737 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#23725 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#23727 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_alt#23734 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: #frontier_alt#23734, #frontier_use_dense#23737, #remaining_alt#23725, #remaining_in_dense#23727, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(true, Bool[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = 1
    Finch.@finch_kernel function kernel_1172076e35a2496599aa7642b8ac6d62(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11 .= false
        for v21 = 1:v12
            v11[v21] <<Finch.initwrite(false)>>= Finch.and(v0[v21],v1[v21])
        end
        return v11,v2,v3,v4,v5,v6,v7,v8,v9,v0,v10
    end
end)

# block kernel 32
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #semiring_operand#23723 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=True))), #frontier_alt#23734 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#23725 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#23727 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: #frontier_alt#23734, #remaining_alt#23725, #remaining_in_dense#23727, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(true, Bool[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = 1
    Finch.@finch_kernel function kernel_676dbc41bb10472f8d8bd72a90088454(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v10 .= false
        for v20 = 1:v11
            if !isequal(Finch.and(v0[v20],v1[v20]),false)
                v10[v20] <<Finch.initwrite(false)>>= Finch.and(v0[v20],v1[v20])
            end
        end
        return v2,v3,v4,v5,v6,v7,v10,v8,v0,v9
    end
end)

# block kernel 33
# arguments: #frontier_stored#23740 :: FiberTensorFType(ElementLevelFType(fv=0.0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#23734 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#23725 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#23727 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_use_dense#23737 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier_alt#23734, #frontier_use_dense#23737, #remaining_alt#23725, #remaining_in_dense#23727, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_945119eebdff459eb9991a58783b56c6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v11[] := (v0[] > (0.1 * finch_size(v1,0)))
        return v2,v11,v3,v4,v5,v6,v7,v1,v8,v9,v10
    end
end)

# block kernel 34
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#23737 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#23725 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#23727 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_alt#23734 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: #frontier_alt#23734, #frontier_use_dense#23737, #remaining_alt#23725, #remaining_in_dense#23727, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = 1
    Finch.@finch_kernel function kernel_91c429589f7d426192ffcf6386dd1760(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v10 .= false
        for v19 = 1:v11
            v10[v19] <<Finch.initwrite(false)>>= v0[v19]
        end
        return v10,v1,v2,v3,v4,v5,v6,v0,v7,v8,v9
    end
end)

# block kernel 35
# arguments: #frontier_use_dense#23737 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#23734 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#23725 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#23727 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_in_dense#23736 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier_alt#23734, #frontier_in_dense#23736, #remaining_alt#23725, #remaining_in_dense#23727, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_8fedcfb558b145a097a2108de883c151(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= v0[]
        return v1,v11,v2,v3,v4,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 36
# arguments: #frontier_alt#23734 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #remaining_alt#23725 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#23727 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: #frontier_alt#23734, #remaining_alt#23725, #remaining_in_dense#23727, G, decomp, degree, delta, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v11 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_473272a36b974aa1937f63b38472a070(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13)
        v10 .= 0
        for v20 = 1:v11
            if !isequal(v0[v20],false)
                for v21 = 1:v13
                    v10[v21] += Finch.and(Finch.and(v0[v20],v1[v21,v20]),v2[Finch.follow(v21)])
                end
            end
        end
        return v0,v2,v3,v1,v4,v5,v10,v6,v7,v8,v9
    end
end)

# block kernel 37
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #remaining_alt#23725 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#23734 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#23727 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: #frontier_alt#23734, #remaining_alt#23725, #remaining_in_dense#23727, G, decomp, degree, delta, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v11 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_c7ccdc7ed83849e5842183801384e321(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13)
        v10 .= 0
        for v20 = 1:v11
            if !isequal(v0[v20],false)
                for v21 = 1:v13
                    v10[v21] += Finch.and(Finch.and(v0[v20],v1[v21,v20]),v2[Finch.follow(v21)])
                end
            end
        end
        return v3,v2,v4,v1,v5,v6,v10,v0,v7,v8,v9
    end
end)

# block kernel 38
# arguments: #remaining_alt#23725 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_alt#23734 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#23727 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #degree#23714 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #semiring_operand#23723 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=True)))
# produces: #frontier_alt#23734, #remaining_alt#23725, #remaining_in_dense#23727, #semiring_operand#23723, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(true, Bool[]), 1))
        v13 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_a3a44181c79c4e599d7c99c53665f0dd(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v22)
        v11 .= 0
        for v24 = 1:v13
            v11[v24] <<Finch.initwrite(0)>>= ifelse(v0[v24],(v1[v24] - v2[v24]),0)
        end
        for v25 = 1:v22
            v12[v25] := (v11[v25] <= v3[])
        end
        return v4,v0,v5,v12,v6,v7,v11,v8,v3,v9,v10
    end
end)

# block kernel 39
# arguments: #semiring_operand#23723 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=True))), ##remaining_alt#23725_stored#23742 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#23734 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#23725 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#23727 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_est#23743 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#23741 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier_alt#23734, #frontier_use_dense#23741, #remaining_alt#23725, #remaining_in_dense#23727, #semiring_operand#23723, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_79b822c4497441ec846c2d07e67158f1

# block kernel 40
# arguments: #remaining_alt#23725 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #semiring_operand#23723 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=True))), #frontier_use_dense#23741 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_in_dense#23727 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_alt#23734 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: #frontier_alt#23734, #frontier_use_dense#23741, #remaining_alt#23725, #remaining_in_dense#23727, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(true, Bool[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = 1
    Finch.@finch_kernel function kernel_e6b15e48ebf3454187de2aa7e150ac09(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11 .= false
        for v21 = 1:v12
            v11[v21] <<Finch.initwrite(false)>>= Finch.and(v0[v21],v1[v21])
        end
        return v11,v2,v0,v3,v4,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 41
# arguments: #remaining_alt#23725 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #semiring_operand#23723 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=True))), #frontier_alt#23734 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#23727 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: #frontier_alt#23734, #remaining_alt#23725, #remaining_in_dense#23727, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(true, Bool[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = 1
    Finch.@finch_kernel function kernel_9a9e480f7741403f9c4e3d59037e8d71(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v10 .= false
        for v20 = 1:v11
            if !isequal(Finch.and(v0[v20],v1[v20]),false)
                v10[v20] <<Finch.initwrite(false)>>= Finch.and(v0[v20],v1[v20])
            end
        end
        return v2,v0,v3,v4,v5,v6,v10,v7,v8,v9
    end
end)

# block kernel 42
# arguments: #frontier_stored#23744 :: FiberTensorFType(ElementLevelFType(fv=0.0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#23734 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#23725 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#23727 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_use_dense#23741 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier_alt#23734, #frontier_use_dense#23741, #remaining_alt#23725, #remaining_in_dense#23727, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_945119eebdff459eb9991a58783b56c6

# block kernel 43
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#23741 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#23725 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#23727 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_alt#23734 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: #frontier_alt#23734, #frontier_use_dense#23741, #remaining_alt#23725, #remaining_in_dense#23727, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_91c429589f7d426192ffcf6386dd1760

# block kernel 44
# arguments: #frontier_use_dense#23741 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#23734 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#23725 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#23727 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_in_dense#23736 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier_alt#23734, #frontier_in_dense#23736, #remaining_alt#23725, #remaining_in_dense#23727, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_8fedcfb558b145a097a2108de883c151

# block kernel 45
# arguments: #frontier_alt#23734 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#23736 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#23725 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#23727 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #frontier_alt#23734, #frontier_in_dense#23736, #remaining_alt#23725, #remaining_in_dense#23727, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = 1
    Finch.@finch_kernel function kernel_3c8704fda7724cdca5e0f7c78f293bc5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11 .= 0
        for v20 = 1:v12
            v11[] += v0[v20]
        end
        return v0,v1,v2,v3,v4,v5,v6,v7,v11,v8,v9,v10
    end
end)

# block kernel 46
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#23734 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#23736 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#23725 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#23727 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #frontier_alt#23734, #frontier_in_dense#23736, #remaining_alt#23725, #remaining_in_dense#23727, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = 1
    Finch.@finch_kernel function kernel_08a42f6af93c424cade5ef1d582cb1bc(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11 .= 0
        for v20 = 1:v12
            v11[] += v0[v20]
        end
        return v1,v2,v3,v4,v5,v6,v7,v0,v11,v8,v9,v10
    end
end)

# block kernel 47
# arguments: frontier_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_alt#23734 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#23736 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#23725 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#23727 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#23722 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#23722, #frontier_alt#23734, #frontier_in_dense#23736, #remaining_alt#23725, #remaining_in_dense#23727, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_2fc8aa51a67b4d2ab8e4b6c1c13ce17e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= (v0[] > 0)
        return v12,v1,v2,v3,v4,v5,v6,v7,v8,v0,v9,v10,v11
    end
end)

# block kernel 48
# arguments: #remaining_in_dense#23727 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_in_dense#23736 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#23725 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_in_alt#23733 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier_in_dense#23736, #remaining_alt#23725, #remaining_in_alt#23733, G, decomp, degree, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_6112899b2def4f85b52b9f01e69a27d0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v9 .= false
        v9[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v2,v9,v3,v4,v5,v6,v7,v8
    end
end)

# block kernel 49
# arguments: #remaining_alt#23725 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#23736 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: #frontier_in_dense#23736, G, decomp, degree, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = 1
    Finch.@finch_kernel function kernel_4c40d2b4e3f54a28a842d578da3ebdef(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v7 .= false
        for v14 = 1:v8
            v7[v14] <<Finch.initwrite(false)>>= v0[v14]
        end
        return v1,v2,v3,v4,v5,v7,v6
    end
end)

# block kernel 50
# arguments: remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #condition#23721 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#23721, G, decomp, degree, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_b91a90dcca8f4855b9a8b97eb4ed1ca4(v0,v1,v2,v3,v4,v5,v6)
        v6 .= false
        v6[] <<Finch.initwrite(false)>>= (v0[] > 0)
        return v6,v1,v2,v3,v4,v5,v0
    end
end)

glam_alloc_1() = Finch.Tensor(Finch.ElementLevel(0, Vector{Int64}(undef, 1)))
const GLAM_POOL_1 = glam_pool(typeof(glam_alloc_1()))
glam_alloc_2(d1) = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Vector{Int64}(undef, d1)), d1))
const GLAM_POOL_2 = glam_pool(typeof(glam_alloc_2(1)))
glam_alloc_3(d1) = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Vector{Bool}(undef, d1)), d1))
const GLAM_POOL_3 = glam_pool(typeof(glam_alloc_3(1)))
glam_alloc_4() = Finch.Tensor(Finch.ElementLevel(false, Vector{Bool}(undef, 1)))
const GLAM_POOL_4 = glam_pool(typeof(glam_alloc_4()))
glam_alloc_5(d1) = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Vector{Bool}(undef, d1)), d1, Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, d1), Finch.PlusOneVector(Int64[])))
const GLAM_POOL_5 = glam_pool(typeof(glam_alloc_5(1)))
glam_alloc_6(d1) = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(true, Vector{Bool}(undef, d1)), d1))
const GLAM_POOL_6 = glam_pool(typeof(glam_alloc_6(1)))
glam_alloc_7() = Finch.Tensor(Finch.ElementLevel(0.0, Vector{Float64}(undef, 1)))
const GLAM_POOL_7 = glam_pool(typeof(glam_alloc_7()))

function kcore_all(G)
    local _init_arg_23719, decomp, degree, remaining, remaining_count, k, _condition_23721, frontier, frontier_count, _condition_23722, _init_arg_23726, _remaining_alt_23725, _remaining_in_dense_23727, _init_arg_23735, _frontier_alt_23734, _frontier_in_dense_23736, _remaining_count_23713, _remaining_est_23729, _remaining_use_dense_23728, _remaining_stored_23730, _remaining_est_23731, _remaining_stored_23732, delta, _degree_23714, _semiring_operand_23723, _remaining_stored_23738, _frontier_est_23739, _frontier_use_dense_23737, _frontier_stored_23740, __remaining_alt_23725_stored_23742, _frontier_est_23743, _frontier_use_dense_23741, _frontier_stored_23744, _remaining_in_alt_23733
    glam_args = (G, )
    _init_arg_23719 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_23719, G, ) = kernel_de85015b11aa40b8b876a78b04879820(G, _init_arg_23719)
    decomp = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, fill(Int64(0), Int(_init_arg_23719[]))), Int(_init_arg_23719[])))
    _init_arg_23719 = glam_release!(_init_arg_23719, glam_args)
    degree = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 0), ))
    remaining = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(G, 0), ))
    remaining_count = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    k = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _condition_23721 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
    (_condition_23721, G, decomp, degree, k, remaining, remaining_count, ) = kernel_52cc0b5e40ac43a7b2788b3b531170ac(G, decomp, degree, remaining, remaining_count, k, _condition_23721, finch_size(G, 0), finch_size(G, 1), finch_size(degree, 0), finch_size(remaining, 0))
    while _condition_23721[]
        _condition_23721 = glam_release!(_condition_23721, glam_args)
        frontier = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(degree, 0), ))
        frontier_count = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        _condition_23722 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _init_arg_23726 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (_condition_23722, _init_arg_23726, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, ) = kernel_ab1658bc15b14afb815cf46264b110a9(k, degree, remaining, decomp, G, remaining_count, frontier, frontier_count, _condition_23722, _init_arg_23726, finch_size(degree, 0), finch_size(remaining, 0), finch_size(frontier, 0))
        _remaining_alt_23725 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_23726[]))), Int(_init_arg_23726[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_23726[])), Finch.PlusOneVector(Int64[])))
        _init_arg_23726 = glam_release!(_init_arg_23726, glam_args)
        _remaining_in_dense_23727 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _init_arg_23735 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (_condition_23722, _init_arg_23735, _remaining_alt_23725, _remaining_in_dense_23727, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, ) = kernel_83c60be7480f4b64a6d0c1fd0f911112(frontier, _condition_23722, _remaining_alt_23725, G, decomp, degree, frontier_count, k, remaining, remaining_count, _remaining_in_dense_23727, _init_arg_23735)
        _frontier_alt_23734 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_23735[]))), Int(_init_arg_23735[])))
        _init_arg_23735 = glam_release!(_init_arg_23735, glam_args)
        _frontier_in_dense_23736 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (_condition_23722, _frontier_alt_23734, _frontier_in_dense_23736, _remaining_alt_23725, _remaining_in_dense_23727, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, ) = kernel_fec421e1cd964232b6cd47c1c0d86ae5(_condition_23722, _frontier_alt_23734, _remaining_alt_23725, _remaining_in_dense_23727, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, _frontier_in_dense_23736)
        while _condition_23722[]
            _condition_23722 = glam_release!(_condition_23722, glam_args)
            _remaining_count_23713 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            glam_release!(remaining_count, glam_args)
            (_frontier_alt_23734, _frontier_in_dense_23736, _remaining_alt_23725, _remaining_in_dense_23727, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_b87310fc07034e49b6e62a7c558e6f3d(remaining_count, frontier_count, _frontier_alt_23734, _frontier_in_dense_23736, _remaining_alt_23725, _remaining_in_dense_23727, G, decomp, degree, frontier, k, remaining, _remaining_count_23713)
            frontier_count = glam_release!(frontier_count, glam_args)
            if _frontier_in_dense_23736[]
                if _remaining_in_dense_23727[]
                    _remaining_in_dense_23727 = glam_release!(_remaining_in_dense_23727, glam_args)
                    _remaining_est_23729 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _remaining_use_dense_23728 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (_frontier_alt_23734, _frontier_in_dense_23736, _remaining_alt_23725, _remaining_use_dense_23728, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_8ef900a411424cbbb528a37a66c6069a(remaining, _frontier_alt_23734, _frontier_in_dense_23736, _remaining_alt_23725, G, decomp, degree, frontier, k, remaining_count, _remaining_est_23729, _remaining_use_dense_23728)
                    _remaining_est_23729 = glam_release!(_remaining_est_23729, glam_args)
                    if _remaining_use_dense_23728[]
                        (_frontier_alt_23734, _frontier_in_dense_23736, _remaining_alt_23725, _remaining_use_dense_23728, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_a443cc44fb1442a7a8f4fe46b486da08(remaining, _frontier_alt_23734, _frontier_in_dense_23736, _remaining_alt_23725, _remaining_use_dense_23728, G, decomp, degree, frontier, k, remaining_count, finch_size(_frontier_alt_23734, 0))
                    else
                        _remaining_alt_23725 = glam_release!(_remaining_alt_23725, glam_args)
                        _remaining_alt_23725 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(remaining, 0), ))
                        (_frontier_alt_23734, _frontier_in_dense_23736, _remaining_alt_23725, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_923ce13e414a4f94961cd245bc077e18(remaining, _frontier_alt_23734, _frontier_in_dense_23736, G, decomp, degree, frontier, k, remaining_count, _remaining_alt_23725, finch_size(remaining, 0))
                        _remaining_use_dense_23728 = glam_release!(_remaining_use_dense_23728, glam_args)
                        _remaining_stored_23730 = glam_dimension_size(_remaining_alt_23725, 0)
                        _remaining_use_dense_23728 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (_frontier_alt_23734, _frontier_in_dense_23736, _remaining_alt_23725, _remaining_use_dense_23728, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_f4eead2e8c6d490980af9b6c72509628(_remaining_stored_23730, _remaining_alt_23725, _frontier_alt_23734, _frontier_in_dense_23736, G, decomp, degree, frontier, k, remaining, remaining_count, _remaining_use_dense_23728)
                        _remaining_stored_23730 = glam_release!(_remaining_stored_23730, glam_args)
                        if _remaining_use_dense_23728[]
                            remaining = glam_release!(remaining, glam_args)
                            remaining = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_remaining_alt_23725, 0), ))
                            (_frontier_alt_23734, _frontier_in_dense_23736, _remaining_alt_23725, _remaining_use_dense_23728, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_22ac06af7be24779a2649caa9f816fd1(_remaining_alt_23725, _frontier_alt_23734, _frontier_in_dense_23736, _remaining_use_dense_23728, G, decomp, degree, frontier, k, remaining_count, remaining, finch_size(_remaining_alt_23725, 0))
                        end
                    end
                else
                    _remaining_in_dense_23727 = glam_release!(_remaining_in_dense_23727, glam_args)
                    _remaining_est_23731 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _remaining_use_dense_23728 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (_frontier_alt_23734, _frontier_in_dense_23736, _remaining_alt_23725, _remaining_use_dense_23728, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_9cab6cc8389b4882bb58816ddc32dddf(_remaining_alt_23725, remaining, _frontier_alt_23734, _frontier_in_dense_23736, G, decomp, degree, frontier, k, remaining_count, _remaining_est_23731, _remaining_use_dense_23728)
                    _remaining_est_23731 = glam_release!(_remaining_est_23731, glam_args)
                    if _remaining_use_dense_23728[]
                        remaining = glam_release!(remaining, glam_args)
                        remaining = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_remaining_alt_23725, 0), ))
                        (_frontier_alt_23734, _frontier_in_dense_23736, _remaining_alt_23725, _remaining_use_dense_23728, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_aca758416e8f486aa16e3ebf950755bd(_remaining_alt_23725, _frontier_alt_23734, _frontier_in_dense_23736, _remaining_use_dense_23728, G, decomp, degree, frontier, k, remaining_count, remaining, finch_size(_remaining_alt_23725, 0))
                    else
                        (_frontier_alt_23734, _frontier_in_dense_23736, _remaining_alt_23725, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_440dc4c8dc74463b95e1360be2a09c7f(_remaining_alt_23725, _frontier_alt_23734, _frontier_in_dense_23736, G, decomp, degree, frontier, k, remaining, remaining_count, finch_size(_frontier_alt_23734, 0))
                        _remaining_use_dense_23728 = glam_release!(_remaining_use_dense_23728, glam_args)
                        _remaining_stored_23732 = glam_dimension_size(_remaining_alt_23725, 0)
                        _remaining_use_dense_23728 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (_frontier_alt_23734, _frontier_in_dense_23736, _remaining_alt_23725, _remaining_use_dense_23728, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_f4eead2e8c6d490980af9b6c72509628(_remaining_stored_23732, _remaining_alt_23725, _frontier_alt_23734, _frontier_in_dense_23736, G, decomp, degree, frontier, k, remaining, remaining_count, _remaining_use_dense_23728)
                        _remaining_stored_23732 = glam_release!(_remaining_stored_23732, glam_args)
                        if _remaining_use_dense_23728[]
                            remaining = glam_release!(remaining, glam_args)
                            remaining = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_remaining_alt_23725, 0), ))
                            (_frontier_alt_23734, _frontier_in_dense_23736, _remaining_alt_23725, _remaining_use_dense_23728, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_22ac06af7be24779a2649caa9f816fd1(_remaining_alt_23725, _frontier_alt_23734, _frontier_in_dense_23736, _remaining_use_dense_23728, G, decomp, degree, frontier, k, remaining_count, remaining, finch_size(_remaining_alt_23725, 0))
                        end
                    end
                end
            else
                if _remaining_in_dense_23727[]
                    _remaining_in_dense_23727 = glam_release!(_remaining_in_dense_23727, glam_args)
                    _remaining_est_23729 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _remaining_use_dense_23728 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (_frontier_alt_23734, _frontier_in_dense_23736, _remaining_alt_23725, _remaining_use_dense_23728, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_8ef900a411424cbbb528a37a66c6069a(remaining, _frontier_alt_23734, _frontier_in_dense_23736, _remaining_alt_23725, G, decomp, degree, frontier, k, remaining_count, _remaining_est_23729, _remaining_use_dense_23728)
                    _remaining_est_23729 = glam_release!(_remaining_est_23729, glam_args)
                    if _remaining_use_dense_23728[]
                        (_frontier_alt_23734, _frontier_in_dense_23736, _remaining_alt_23725, _remaining_use_dense_23728, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_c42c431911c142f09d961372d97094d5(remaining, frontier, _frontier_alt_23734, _frontier_in_dense_23736, _remaining_alt_23725, _remaining_use_dense_23728, G, decomp, degree, k, remaining_count, finch_size(frontier, 0))
                    else
                        _remaining_alt_23725 = glam_release!(_remaining_alt_23725, glam_args)
                        _remaining_alt_23725 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(remaining, 0), ))
                        (_frontier_alt_23734, _frontier_in_dense_23736, _remaining_alt_23725, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_315ded5a4dbc435bbe4f061f7ed2a610(remaining, frontier, _frontier_alt_23734, _frontier_in_dense_23736, G, decomp, degree, k, remaining_count, _remaining_alt_23725, finch_size(remaining, 0))
                        _remaining_use_dense_23728 = glam_release!(_remaining_use_dense_23728, glam_args)
                        _remaining_stored_23730 = glam_dimension_size(_remaining_alt_23725, 0)
                        _remaining_use_dense_23728 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (_frontier_alt_23734, _frontier_in_dense_23736, _remaining_alt_23725, _remaining_use_dense_23728, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_f4eead2e8c6d490980af9b6c72509628(_remaining_stored_23730, _remaining_alt_23725, _frontier_alt_23734, _frontier_in_dense_23736, G, decomp, degree, frontier, k, remaining, remaining_count, _remaining_use_dense_23728)
                        _remaining_stored_23730 = glam_release!(_remaining_stored_23730, glam_args)
                        if _remaining_use_dense_23728[]
                            remaining = glam_release!(remaining, glam_args)
                            remaining = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_remaining_alt_23725, 0), ))
                            (_frontier_alt_23734, _frontier_in_dense_23736, _remaining_alt_23725, _remaining_use_dense_23728, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_22ac06af7be24779a2649caa9f816fd1(_remaining_alt_23725, _frontier_alt_23734, _frontier_in_dense_23736, _remaining_use_dense_23728, G, decomp, degree, frontier, k, remaining_count, remaining, finch_size(_remaining_alt_23725, 0))
                        end
                    end
                else
                    _remaining_in_dense_23727 = glam_release!(_remaining_in_dense_23727, glam_args)
                    _remaining_est_23731 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _remaining_use_dense_23728 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (_frontier_alt_23734, _frontier_in_dense_23736, _remaining_alt_23725, _remaining_use_dense_23728, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_9cab6cc8389b4882bb58816ddc32dddf(_remaining_alt_23725, remaining, _frontier_alt_23734, _frontier_in_dense_23736, G, decomp, degree, frontier, k, remaining_count, _remaining_est_23731, _remaining_use_dense_23728)
                    _remaining_est_23731 = glam_release!(_remaining_est_23731, glam_args)
                    if _remaining_use_dense_23728[]
                        remaining = glam_release!(remaining, glam_args)
                        remaining = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_remaining_alt_23725, 0), ))
                        (_frontier_alt_23734, _frontier_in_dense_23736, _remaining_alt_23725, _remaining_use_dense_23728, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_4b581c9c40774ef5888381b059b113ec(_remaining_alt_23725, frontier, _frontier_alt_23734, _frontier_in_dense_23736, _remaining_use_dense_23728, G, decomp, degree, k, remaining_count, remaining, finch_size(_remaining_alt_23725, 0))
                    else
                        (_frontier_alt_23734, _frontier_in_dense_23736, _remaining_alt_23725, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_aa0b847ae0a44a1d95c023fec04d70bd(_remaining_alt_23725, frontier, _frontier_alt_23734, _frontier_in_dense_23736, G, decomp, degree, k, remaining, remaining_count, finch_size(frontier, 0))
                        _remaining_use_dense_23728 = glam_release!(_remaining_use_dense_23728, glam_args)
                        _remaining_stored_23732 = glam_dimension_size(_remaining_alt_23725, 0)
                        _remaining_use_dense_23728 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (_frontier_alt_23734, _frontier_in_dense_23736, _remaining_alt_23725, _remaining_use_dense_23728, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_f4eead2e8c6d490980af9b6c72509628(_remaining_stored_23732, _remaining_alt_23725, _frontier_alt_23734, _frontier_in_dense_23736, G, decomp, degree, frontier, k, remaining, remaining_count, _remaining_use_dense_23728)
                        _remaining_stored_23732 = glam_release!(_remaining_stored_23732, glam_args)
                        if _remaining_use_dense_23728[]
                            remaining = glam_release!(remaining, glam_args)
                            remaining = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_remaining_alt_23725, 0), ))
                            (_frontier_alt_23734, _frontier_in_dense_23736, _remaining_alt_23725, _remaining_use_dense_23728, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_22ac06af7be24779a2649caa9f816fd1(_remaining_alt_23725, _frontier_alt_23734, _frontier_in_dense_23736, _remaining_use_dense_23728, G, decomp, degree, frontier, k, remaining_count, remaining, finch_size(_remaining_alt_23725, 0))
                        end
                    end
                end
            end
            _remaining_in_dense_23727 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            (_frontier_alt_23734, _frontier_in_dense_23736, _remaining_alt_23725, _remaining_in_dense_23727, _remaining_use_dense_23728, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_45315dc93c2c4817aec4175bdc8f3626(_remaining_use_dense_23728, _frontier_alt_23734, _frontier_in_dense_23736, _remaining_alt_23725, G, decomp, degree, frontier, k, remaining, remaining_count, _remaining_in_dense_23727)
            if _remaining_use_dense_23728[]
                _remaining_use_dense_23728 = glam_release!(_remaining_use_dense_23728, glam_args)
                if _frontier_in_dense_23736[]
                    _frontier_in_dense_23736 = glam_release!(_frontier_in_dense_23736, glam_args)
                    delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
                    (_frontier_alt_23734, _remaining_alt_23725, _remaining_in_dense_23727, G, decomp, degree, delta, frontier, k, remaining, remaining_count, ) = kernel_0535c3e663474917a576a3f5c77f0278(_frontier_alt_23734, G, remaining, _remaining_alt_23725, _remaining_in_dense_23727, decomp, degree, frontier, k, remaining_count, delta, finch_size(_frontier_alt_23734, 0), finch_size(G, 1))
                else
                    _frontier_in_dense_23736 = glam_release!(_frontier_in_dense_23736, glam_args)
                    delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
                    (_frontier_alt_23734, _remaining_alt_23725, _remaining_in_dense_23727, G, decomp, degree, delta, frontier, k, remaining, remaining_count, ) = kernel_55808283fbe84a1f992474a3fb953a2d(frontier, G, remaining, _frontier_alt_23734, _remaining_alt_23725, _remaining_in_dense_23727, decomp, degree, k, remaining_count, delta, finch_size(frontier, 0), finch_size(G, 1))
                end
                _degree_23714 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(remaining, 0), ))
                _semiring_operand_23723 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(remaining, 0), ))
                glam_release!(degree, glam_args)
                (_frontier_alt_23734, _remaining_alt_23725, _remaining_in_dense_23727, _semiring_operand_23723, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_5704953ad351495e9514a6f2ae991364(remaining, degree, delta, k, _frontier_alt_23734, _remaining_alt_23725, _remaining_in_dense_23727, G, decomp, frontier, remaining_count, _degree_23714, _semiring_operand_23723, finch_size(remaining, 0), finch_size(_degree_23714, 0))
                delta = glam_release!(delta, glam_args)
                _remaining_stored_23738 = glam_dimension_size(remaining, 0)
                _frontier_est_23739 = glam_acquire(glam_alloc_7, GLAM_POOL_7, ())
                _frontier_use_dense_23737 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (_frontier_alt_23734, _frontier_use_dense_23737, _remaining_alt_23725, _remaining_in_dense_23727, _semiring_operand_23723, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_79b822c4497441ec846c2d07e67158f1(_semiring_operand_23723, _remaining_stored_23738, _frontier_alt_23734, _remaining_alt_23725, _remaining_in_dense_23727, G, decomp, degree, frontier, k, remaining, remaining_count, _frontier_est_23739, _frontier_use_dense_23737)
                _frontier_est_23739 = glam_release!(_frontier_est_23739, glam_args)
                _remaining_stored_23738 = glam_release!(_remaining_stored_23738, glam_args)
                if _frontier_use_dense_23737[]
                    _frontier_alt_23734 = glam_release!(_frontier_alt_23734, glam_args)
                    _frontier_alt_23734 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(remaining, 0), ))
                    (_frontier_alt_23734, _frontier_use_dense_23737, _remaining_alt_23725, _remaining_in_dense_23727, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_1172076e35a2496599aa7642b8ac6d62(remaining, _semiring_operand_23723, _frontier_use_dense_23737, _remaining_alt_23725, _remaining_in_dense_23727, G, decomp, degree, frontier, k, remaining_count, _frontier_alt_23734, finch_size(remaining, 0))
                    _semiring_operand_23723 = glam_release!(_semiring_operand_23723, glam_args)
                else
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(remaining, 0), ))
                    (_frontier_alt_23734, _remaining_alt_23725, _remaining_in_dense_23727, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_676dbc41bb10472f8d8bd72a90088454(remaining, _semiring_operand_23723, _frontier_alt_23734, _remaining_alt_23725, _remaining_in_dense_23727, G, decomp, degree, k, remaining_count, frontier, finch_size(remaining, 0))
                    _frontier_use_dense_23737 = glam_release!(_frontier_use_dense_23737, glam_args)
                    _semiring_operand_23723 = glam_release!(_semiring_operand_23723, glam_args)
                    _frontier_stored_23740 = glam_dimension_size(frontier, 0)
                    _frontier_use_dense_23737 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (_frontier_alt_23734, _frontier_use_dense_23737, _remaining_alt_23725, _remaining_in_dense_23727, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_945119eebdff459eb9991a58783b56c6(_frontier_stored_23740, frontier, _frontier_alt_23734, _remaining_alt_23725, _remaining_in_dense_23727, G, decomp, degree, k, remaining, remaining_count, _frontier_use_dense_23737)
                    _frontier_stored_23740 = glam_release!(_frontier_stored_23740, glam_args)
                    if _frontier_use_dense_23737[]
                        _frontier_alt_23734 = glam_release!(_frontier_alt_23734, glam_args)
                        _frontier_alt_23734 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(frontier, 0), ))
                        (_frontier_alt_23734, _frontier_use_dense_23737, _remaining_alt_23725, _remaining_in_dense_23727, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_91c429589f7d426192ffcf6386dd1760(frontier, _frontier_use_dense_23737, _remaining_alt_23725, _remaining_in_dense_23727, G, decomp, degree, k, remaining, remaining_count, _frontier_alt_23734, finch_size(frontier, 0))
                    end
                end
                _frontier_in_dense_23736 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (_frontier_alt_23734, _frontier_in_dense_23736, _remaining_alt_23725, _remaining_in_dense_23727, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_8fedcfb558b145a097a2108de883c151(_frontier_use_dense_23737, _frontier_alt_23734, _remaining_alt_23725, _remaining_in_dense_23727, G, decomp, degree, frontier, k, remaining, remaining_count, _frontier_in_dense_23736)
                _frontier_use_dense_23737 = glam_release!(_frontier_use_dense_23737, glam_args)
            else
                _remaining_use_dense_23728 = glam_release!(_remaining_use_dense_23728, glam_args)
                if _frontier_in_dense_23736[]
                    _frontier_in_dense_23736 = glam_release!(_frontier_in_dense_23736, glam_args)
                    delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
                    (_frontier_alt_23734, _remaining_alt_23725, _remaining_in_dense_23727, G, decomp, degree, delta, frontier, k, remaining, remaining_count, ) = kernel_473272a36b974aa1937f63b38472a070(_frontier_alt_23734, G, _remaining_alt_23725, _remaining_in_dense_23727, decomp, degree, frontier, k, remaining, remaining_count, delta, finch_size(_frontier_alt_23734, 0), finch_size(G, 1))
                else
                    _frontier_in_dense_23736 = glam_release!(_frontier_in_dense_23736, glam_args)
                    delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
                    (_frontier_alt_23734, _remaining_alt_23725, _remaining_in_dense_23727, G, decomp, degree, delta, frontier, k, remaining, remaining_count, ) = kernel_c7ccdc7ed83849e5842183801384e321(frontier, G, _remaining_alt_23725, _frontier_alt_23734, _remaining_in_dense_23727, decomp, degree, k, remaining, remaining_count, delta, finch_size(frontier, 0), finch_size(G, 1))
                end
                _degree_23714 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_remaining_alt_23725, 0), ))
                _semiring_operand_23723 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_remaining_alt_23725, 0), ))
                glam_release!(degree, glam_args)
                (_frontier_alt_23734, _remaining_alt_23725, _remaining_in_dense_23727, _semiring_operand_23723, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_a3a44181c79c4e599d7c99c53665f0dd(_remaining_alt_23725, degree, delta, k, _frontier_alt_23734, _remaining_in_dense_23727, G, decomp, frontier, remaining, remaining_count, _degree_23714, _semiring_operand_23723, finch_size(_remaining_alt_23725, 0), finch_size(_degree_23714, 0))
                delta = glam_release!(delta, glam_args)
                __remaining_alt_23725_stored_23742 = glam_dimension_size(_remaining_alt_23725, 0)
                _frontier_est_23743 = glam_acquire(glam_alloc_7, GLAM_POOL_7, ())
                _frontier_use_dense_23741 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (_frontier_alt_23734, _frontier_use_dense_23741, _remaining_alt_23725, _remaining_in_dense_23727, _semiring_operand_23723, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_79b822c4497441ec846c2d07e67158f1(_semiring_operand_23723, __remaining_alt_23725_stored_23742, _frontier_alt_23734, _remaining_alt_23725, _remaining_in_dense_23727, G, decomp, degree, frontier, k, remaining, remaining_count, _frontier_est_23743, _frontier_use_dense_23741)
                __remaining_alt_23725_stored_23742 = glam_release!(__remaining_alt_23725_stored_23742, glam_args)
                _frontier_est_23743 = glam_release!(_frontier_est_23743, glam_args)
                if _frontier_use_dense_23741[]
                    _frontier_alt_23734 = glam_release!(_frontier_alt_23734, glam_args)
                    _frontier_alt_23734 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_remaining_alt_23725, 0), ))
                    (_frontier_alt_23734, _frontier_use_dense_23741, _remaining_alt_23725, _remaining_in_dense_23727, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_e6b15e48ebf3454187de2aa7e150ac09(_remaining_alt_23725, _semiring_operand_23723, _frontier_use_dense_23741, _remaining_in_dense_23727, G, decomp, degree, frontier, k, remaining, remaining_count, _frontier_alt_23734, finch_size(_remaining_alt_23725, 0))
                    _semiring_operand_23723 = glam_release!(_semiring_operand_23723, glam_args)
                else
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_remaining_alt_23725, 0), ))
                    (_frontier_alt_23734, _remaining_alt_23725, _remaining_in_dense_23727, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_9a9e480f7741403f9c4e3d59037e8d71(_remaining_alt_23725, _semiring_operand_23723, _frontier_alt_23734, _remaining_in_dense_23727, G, decomp, degree, k, remaining, remaining_count, frontier, finch_size(_remaining_alt_23725, 0))
                    _frontier_use_dense_23741 = glam_release!(_frontier_use_dense_23741, glam_args)
                    _semiring_operand_23723 = glam_release!(_semiring_operand_23723, glam_args)
                    _frontier_stored_23744 = glam_dimension_size(frontier, 0)
                    _frontier_use_dense_23741 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (_frontier_alt_23734, _frontier_use_dense_23741, _remaining_alt_23725, _remaining_in_dense_23727, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_945119eebdff459eb9991a58783b56c6(_frontier_stored_23744, frontier, _frontier_alt_23734, _remaining_alt_23725, _remaining_in_dense_23727, G, decomp, degree, k, remaining, remaining_count, _frontier_use_dense_23741)
                    _frontier_stored_23744 = glam_release!(_frontier_stored_23744, glam_args)
                    if _frontier_use_dense_23741[]
                        _frontier_alt_23734 = glam_release!(_frontier_alt_23734, glam_args)
                        _frontier_alt_23734 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(frontier, 0), ))
                        (_frontier_alt_23734, _frontier_use_dense_23741, _remaining_alt_23725, _remaining_in_dense_23727, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_91c429589f7d426192ffcf6386dd1760(frontier, _frontier_use_dense_23741, _remaining_alt_23725, _remaining_in_dense_23727, G, decomp, degree, k, remaining, remaining_count, _frontier_alt_23734, finch_size(frontier, 0))
                    end
                end
                _frontier_in_dense_23736 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (_frontier_alt_23734, _frontier_in_dense_23736, _remaining_alt_23725, _remaining_in_dense_23727, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_8fedcfb558b145a097a2108de883c151(_frontier_use_dense_23741, _frontier_alt_23734, _remaining_alt_23725, _remaining_in_dense_23727, G, decomp, degree, frontier, k, remaining, remaining_count, _frontier_in_dense_23736)
                _frontier_use_dense_23741 = glam_release!(_frontier_use_dense_23741, glam_args)
            end
            if _frontier_in_dense_23736[]
                frontier_count = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                (_frontier_alt_23734, _frontier_in_dense_23736, _remaining_alt_23725, _remaining_in_dense_23727, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, ) = kernel_3c8704fda7724cdca5e0f7c78f293bc5(_frontier_alt_23734, _frontier_in_dense_23736, _remaining_alt_23725, _remaining_in_dense_23727, G, decomp, degree, frontier, k, remaining, remaining_count, frontier_count, finch_size(_frontier_alt_23734, 0))
            else
                frontier_count = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                (_frontier_alt_23734, _frontier_in_dense_23736, _remaining_alt_23725, _remaining_in_dense_23727, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, ) = kernel_08a42f6af93c424cade5ef1d582cb1bc(frontier, _frontier_alt_23734, _frontier_in_dense_23736, _remaining_alt_23725, _remaining_in_dense_23727, G, decomp, degree, k, remaining, remaining_count, frontier_count, finch_size(frontier, 0))
            end
            _condition_23722 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            (_condition_23722, _frontier_alt_23734, _frontier_in_dense_23736, _remaining_alt_23725, _remaining_in_dense_23727, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, ) = kernel_2fc8aa51a67b4d2ab8e4b6c1c13ce17e(frontier_count, _frontier_alt_23734, _frontier_in_dense_23736, _remaining_alt_23725, _remaining_in_dense_23727, G, decomp, degree, frontier, k, remaining, remaining_count, _condition_23722)
        end
        _condition_23722 = glam_release!(_condition_23722, glam_args)
        _remaining_in_alt_23733 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (_frontier_in_dense_23736, _remaining_alt_23725, _remaining_in_alt_23733, G, decomp, degree, k, remaining, remaining_count, ) = kernel_6112899b2def4f85b52b9f01e69a27d0(_remaining_in_dense_23727, _frontier_in_dense_23736, _remaining_alt_23725, G, decomp, degree, k, remaining, remaining_count, _remaining_in_alt_23733)
        _frontier_alt_23734 = glam_release!(_frontier_alt_23734, glam_args)
        _remaining_in_dense_23727 = glam_release!(_remaining_in_dense_23727, glam_args)
        frontier = glam_release!(frontier, glam_args)
        frontier_count = glam_release!(frontier_count, glam_args)
        if _remaining_in_alt_23733[]
            _remaining_in_alt_23733 = glam_release!(_remaining_in_alt_23733, glam_args)
            remaining = glam_release!(remaining, glam_args)
            remaining = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_remaining_alt_23725, 0), ))
            (_frontier_in_dense_23736, G, decomp, degree, k, remaining, remaining_count, ) = kernel_4c40d2b4e3f54a28a842d578da3ebdef(_remaining_alt_23725, _frontier_in_dense_23736, G, decomp, degree, k, remaining_count, remaining, finch_size(_remaining_alt_23725, 0))
            _remaining_alt_23725 = glam_release!(_remaining_alt_23725, glam_args)
        else
            _remaining_in_alt_23733 = glam_release!(_remaining_in_alt_23733, glam_args)
            _remaining_alt_23725 = glam_release!(_remaining_alt_23725, glam_args)
        end
        if _frontier_in_dense_23736[]
            _frontier_in_dense_23736 = glam_release!(_frontier_in_dense_23736, glam_args)
        else
            _frontier_in_dense_23736 = glam_release!(_frontier_in_dense_23736, glam_args)
        end
        _condition_23721 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (_condition_23721, G, decomp, degree, k, remaining, remaining_count, ) = kernel_b91a90dcca8f4855b9a8b97eb4ed1ca4(remaining_count, G, decomp, degree, k, remaining, _condition_23721)
    end
    _condition_23721 = glam_release!(_condition_23721, glam_args)
    return (decomp, )
end

function glam_call(sources, perms, targets, args...)
    empty!(GLAM_TRANSPOSES)
    empty!(GLAM_PROVIDED)
    glam_register_transposes!(sources, perms, targets)
    results = kcore_all(args...)
    empty!(GLAM_TRANSPOSES)
    empty!(GLAM_PROVIDED)
    return results
end

end
