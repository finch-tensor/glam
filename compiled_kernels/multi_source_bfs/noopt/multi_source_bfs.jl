module Glam_multi_source_bfs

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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #init_arg#6193 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#6194 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#6193, #init_arg#6194, G, S
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_f49cd9b1d3db4307bcc1bf2ed0b318c1(v0,v1,v2,v3)
        v2[] := finch_size(v0,0)
        v3[] := finch_size(v1,0)
        return v2,v3,v1,v0
    end
end)

# block kernel 1
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), #init_arg#6195 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#6196 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#6195, #init_arg#6196, G, S, level
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_b7670b9b12d24a7fba90764715ee4d52(v0,v1,v2,v3,v4)
        v3[] := finch_size(v0,0)
        v4[] := finch_size(v1,0)
        return v3,v4,v1,v0,v2
    end
end)

# block kernel 2
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#6197 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#6198 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#6197, #init_arg#6198, G, frontier, level, level_idx, nonempty, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = 1
        v10 = 1
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_e1ed0d5de3a3488a895799725db77ac0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v17,v18)
        v4 .= false
        for v19 = 1:v9
            for v20 = 1:v10
                if !isequal(v0[v20,v19],false)
                    v4[v20,v19] <<Finch.initwrite(false)>>= v0[v20,v19]
                end
            end
        end
        v5[] := 1
        v6 .= false
        for v21 = 1:v17
            for v22 = 1:v18
                v6[] |= v4[v22,v21]
            end
        end
        v7[] := finch_size(v4,0)
        v8[] := finch_size(v4,1)
        return v7,v8,v1,v4,v2,v5,v6,v3
    end
end)

# block kernel 3
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier#6190 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #init_arg#6201 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#6202 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #frontier#6190, #init_arg#6201, #init_arg#6202, G, frontier, level, level_idx, nonempty, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_8e24676891e84dd8ac1647e09f6a7c7e(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v7[] := finch_size(v0,0)
        v8[] := finch_size(v0,1)
        return v1,v7,v8,v2,v0,v3,v4,v5,v6
    end
end)

# block kernel 4
# arguments: visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier#6190 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6200 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_in_dense#6203 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#6209 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#6210 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #frontier#6190, #frontier_alt#6200, #frontier_in_dense#6203, #init_arg#6209, #init_arg#6210, G, frontier, level, level_idx, nonempty, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_c7b48660596a462db241d63cee460887(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v8[] := false
        v9[] := finch_size(v0,0)
        v10[] := finch_size(v0,1)
        return v1,v2,v8,v9,v10,v3,v4,v5,v6,v7,v0
    end
end)

# block kernel 5
# arguments: #frontier#6190 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6200 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6203 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#6208 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#6211 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#6217 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#6218 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #frontier_alt#6200, #frontier_in_dense#6203, #init_arg#6217, #init_arg#6218, #visited_alt#6208, #visited_in_dense#6211, G, frontier, level, level_idx, nonempty, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_241a0ed53fd347beb94922fec4c54a30(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v10[] := false
        v11[] := finch_size(v0,0)
        v12[] := finch_size(v0,1)
        return v1,v2,v11,v12,v3,v10,v4,v5,v6,v7,v8,v9
    end
end)

# block kernel 6
# arguments: ##frontier#6190_alt#6216 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6200 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6203 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#6208 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#6211 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#6190_in_dense#6219 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6190_alt#6216, ##frontier#6190_in_dense#6219, #frontier_alt#6200, #frontier_in_dense#6203, #visited_alt#6208, #visited_in_dense#6211, G, frontier, level, level_idx, nonempty, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_ed20e1f819424fee928de512647704f2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v11[] := false
        return v0,v11,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 7
# arguments: level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##frontier#6190_alt#6216 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6190_in_dense#6219 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#6200 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6203 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#6208 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#6211 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#6190 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6190_alt#6216, ##frontier#6190_in_dense#6219, #frontier#6190, #frontier_alt#6200, #frontier_in_dense#6203, #visited_alt#6208, #visited_in_dense#6211, G, frontier, level, level_idx, nonempty, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = 1
        v16 = 1
        v20 = 1
        v27 = 1
        v28 = 1
    Finch.@finch_kernel function kernel_5822063fb8b1431280c4c7bebef71679(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v15,v16,v20,v27,v28)
        for v29 = 1:v15
            for v30 = 1:v16
                v0[v30,v29] |= (v1[v30,v29] * v2[])
            end
        end
        for v31 = 1:v15
            for v32 = 1:v16
                if !isequal(v1[v32,v31],false)
                    v3[v32,v31] |= v1[v32,v31]
                end
            end
        end
        v11 .= false
        for v33 = 1:v15
            for v34 = 1:v16
                if !isequal(v1[v34,v33],false)
                    for v35 = 1:v20
                        if !isequal(Finch.and(Finch.and(v1[v34,v33],v4[v35,v34]),!(v3[Finch.follow(v35),v33])),false)
                            v11[v35,v33] |= Finch.and(Finch.and(v1[v34,v33],v4[v35,v34]),!(v3[Finch.follow(v35),v33]))
                        end
                    end
                end
            end
        end
        v1 .= false
        for v36 = 1:v27
            for v37 = 1:v28
                if !isequal(v11[v37,v36],false)
                    v1[v37,v36] <<Finch.initwrite(false)>>= v11[v37,v36]
                end
            end
        end
        v2[] += 1
        v12 .= false
        for v38 = 1:v27
            for v39 = 1:v28
                v12[] |= v11[v39,v38]
            end
        end
        return v5,v6,v11,v7,v8,v9,v10,v4,v1,v0,v2,v12,v3
    end
end)

# block kernel 8
# arguments: level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), #frontier_alt#6200 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#6190_alt#6216 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6190_in_dense#6219 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#6190 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6203 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#6208 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#6211 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#6190_alt#6216, ##frontier#6190_in_dense#6219, #frontier#6190, #frontier_alt#6200, #frontier_in_dense#6203, #visited_alt#6208, #visited_in_dense#6211, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_e83ad772efaf47d2a896d31e09ad3269(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v14,v15)
        for v28 = 1:v14
            for v29 = 1:v15
                v0[v29,v28] |= (v1[v29,v28] * v2[])
            end
        end
        return v3,v4,v5,v1,v6,v7,v8,v9,v10,v0,v2,v11
    end
end)

# block kernel 9
# arguments: #visited_alt#6208 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6200 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6190_alt#6216 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6190_in_dense#6219 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#6190 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6203 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #visited_use_dense#6212 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6190_alt#6216, ##frontier#6190_in_dense#6219, #frontier#6190, #frontier_alt#6200, #frontier_in_dense#6203, #visited_alt#6208, #visited_use_dense#6212, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_ba3d0f7785dd4afb8cca4c98efd9cb39(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v14,v15)
        for v28 = 1:v14
            for v29 = 1:v15
                v0[v29,v28] |= v1[v29,v28]
            end
        end
        v11[] := true
        return v2,v3,v4,v1,v5,v0,v11,v6,v7,v8,v9,v10
    end
end)

# block kernel 10
# arguments: visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6200 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6190_alt#6216 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6190_in_dense#6219 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#6190 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6203 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#6208 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##frontier#6190_alt#6216, ##frontier#6190_in_dense#6219, #frontier#6190, #frontier_alt#6200, #frontier_in_dense#6203, #visited_alt#6208, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_92b4104b28ff47a2bcaa9a132dcfd16a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v13,v14)
        for v27 = 1:v13
            for v28 = 1:v14
                if !isequal(v1[v28,v27],false)
                    v0[v28,v27] |= v1[v28,v27]
                end
            end
        end
        return v2,v3,v4,v1,v5,v6,v7,v8,v9,v10,v0
    end
end)

# block kernel 11
# arguments: #visited_stored#6213 :: FiberTensorFType(ElementLevelFType(fv=0.0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#6190_alt#6216 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6190_in_dense#6219 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#6190 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6200 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6203 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#6208 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #visited_use_dense#6212 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6190_alt#6216, ##frontier#6190_in_dense#6219, #frontier#6190, #frontier_alt#6200, #frontier_in_dense#6203, #visited_alt#6208, #visited_use_dense#6212, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_2fa3a16b2c3c40f0a698d31b1df9ad63(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12[] := (v0[] > (0.1 * finch_size(v1,1)))
        return v2,v3,v4,v5,v6,v7,v12,v8,v9,v10,v11,v1
    end
end)

# block kernel 12
# arguments: visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#6190_alt#6216 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6190_in_dense#6219 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#6190 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6200 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6203 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_use_dense#6212 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #visited_alt#6208 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#6190_alt#6216, ##frontier#6190_in_dense#6219, #frontier#6190, #frontier_alt#6200, #frontier_in_dense#6203, #visited_alt#6208, #visited_use_dense#6212, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_20453be15c764bf79551be298cb5b03b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v11 .= false
        for v28 = 1:v12
            for v29 = 1:v13
                v11[v29,v28] <<Finch.initwrite(false)>>= v0[v29,v28]
            end
        end
        return v1,v2,v3,v4,v5,v11,v6,v7,v8,v9,v10,v0
    end
end)

# block kernel 13
# arguments: #visited_use_dense#6212 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#6190_alt#6216 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6190_in_dense#6219 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#6190 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6200 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6203 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#6208 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#6211 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6190_alt#6216, ##frontier#6190_in_dense#6219, #frontier#6190, #frontier_alt#6200, #frontier_in_dense#6203, #visited_alt#6208, #visited_in_dense#6211, #visited_use_dense#6212, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_edd8294b77924f2eb26e300e7d3c780c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v12,v0,v7,v8,v9,v10,v11
    end
end)

# block kernel 14
# arguments: #frontier_alt#6200 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #visited_alt#6208 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#6190 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6203 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_in_dense#6211 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#6190_alt#6216 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6190_nnz#6222 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#6190_use_dense#6220 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#6190_to_sparse#6221 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6190_alt#6216, ##frontier#6190_to_sparse#6221, ##frontier#6190_use_dense#6220, #frontier#6190, #frontier_alt#6200, #frontier_in_dense#6203, #visited_alt#6208, #visited_in_dense#6211, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = 1
        v15 = 1
        v17 = 1
        v28 = 1
        v29 = 1
    Finch.@finch_kernel function kernel_2018dcd2b2494fe690882cc652116552(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17,v28,v29)
        v10 .= false
        for v30 = 1:v14
            for v31 = 1:v15
                if !isequal(v0[v31,v30],false)
                    for v32 = 1:v17
                        v10[v32,v30] |= Finch.and(Finch.and(v0[v31,v30],v1[v32,v31]),!(v2[v32,v30]))
                    end
                end
            end
        end
        v11 .= 0
        for v33 = 1:v28
            for v34 = 1:v29
                v11[] += !isequal(v10[v34,v33],false)
            end
        end
        v12[] := (v11[] > (0.1 * (finch_size(v10,0) * finch_size(v10,1))))
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= !(v12[])
        return v10,v13,v12,v3,v0,v4,v2,v5,v1,v6,v7,v8,v9
    end
end)

# block kernel 15
# arguments: ##frontier#6190_alt#6216 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6190_use_dense#6220 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#6200 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6203 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#6208 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#6211 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier#6190 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#6190_alt#6216, ##frontier#6190_use_dense#6220, #frontier#6190, #frontier_alt#6200, #frontier_in_dense#6203, #visited_alt#6208, #visited_in_dense#6211, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_7c6abf61d4ed4b499ad4c565c7fc25c5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v11 .= false
        for v28 = 1:v12
            for v29 = 1:v13
                if !isequal(v0[v29,v28],false)
                    v11[v29,v28] <<Finch.initwrite(false)>>= v0[v29,v28]
                end
            end
        end
        return v0,v1,v11,v2,v3,v4,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 16
# arguments: #frontier_alt#6200 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #visited_alt#6208 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6190_alt#6216 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6203 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_in_dense#6211 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier#6190 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#6190_alt#6216, #frontier#6190, #frontier_alt#6200, #frontier_in_dense#6203, #visited_alt#6208, #visited_in_dense#6211, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = 1
        v12 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_58d52dd1749f495ea5b6ba4f0ff7a3db(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14)
        v10 .= false
        for v27 = 1:v11
            for v28 = 1:v12
                if !isequal(v0[v28,v27],false)
                    for v29 = 1:v14
                        if !isequal(Finch.and(Finch.and(v0[v28,v27],v1[v29,v28]),!(v2[v29,v27])),false)
                            v10[v29,v27] |= Finch.and(Finch.and(v0[v28,v27],v1[v29,v28]),!(v2[v29,v27]))
                        end
                    end
                end
            end
        end
        return v3,v10,v0,v4,v2,v5,v1,v6,v7,v8,v9
    end
end)

# block kernel 17
# arguments: ##frontier#6190_stored#6223 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6190 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#6190_alt#6216 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6200 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6203 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#6208 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#6211 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#6190_use_dense#6220 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6190_alt#6216, ##frontier#6190_use_dense#6220, #frontier#6190, #frontier_alt#6200, #frontier_in_dense#6203, #visited_alt#6208, #visited_in_dense#6211, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_a8a91eeacd9944388ed09468dca39f91(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12[] := (v0[] > (0.1 * finch_size(v1,1)))
        return v2,v12,v1,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 18
# arguments: #frontier#6190 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#6190_use_dense#6220 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#6200 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6203 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#6208 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#6211 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#6190_alt#6216 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#6190_alt#6216, ##frontier#6190_use_dense#6220, #frontier#6190, #frontier_alt#6200, #frontier_in_dense#6203, #visited_alt#6208, #visited_in_dense#6211, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_53c7bd6fa24b45e3a222aac8a22c06e4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v11 .= false
        for v28 = 1:v12
            for v29 = 1:v13
                v11[v29,v28] <<Finch.initwrite(false)>>= v0[v29,v28]
            end
        end
        return v11,v1,v0,v2,v3,v4,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 19
# arguments: ##frontier#6190_use_dense#6220 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#6190_alt#6216 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#6190 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6200 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6203 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#6208 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#6211 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#6190_in_dense#6219 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6190_alt#6216, ##frontier#6190_in_dense#6219, #frontier#6190, #frontier_alt#6200, #frontier_in_dense#6203, #visited_alt#6208, #visited_in_dense#6211, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_77ca9d7b23e841dc9b809aa8a235a371(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= v0[]
        return v1,v12,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 20
# arguments: #frontier_alt#6200 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier#6190 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6203 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#6208 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#6211 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#6190_alt#6216 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6190_nnz#6226 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#6190_use_dense#6224 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#6190_to_sparse#6225 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6190_alt#6216, ##frontier#6190_to_sparse#6225, ##frontier#6190_use_dense#6224, #frontier#6190, #frontier_alt#6200, #frontier_in_dense#6203, #visited_alt#6208, #visited_in_dense#6211, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = 1
        v15 = 1
        v17 = 1
        v28 = 1
        v29 = 1
    Finch.@finch_kernel function kernel_684bada16f6946a7abf3b1b102dcdbce(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17,v28,v29)
        v10 .= false
        for v30 = 1:v14
            for v31 = 1:v15
                if !isequal(v0[v31,v30],false)
                    for v32 = 1:v17
                        v10[v32,v30] |= Finch.and(Finch.and(v0[v31,v30],v1[v32,v31]),!(v2[Finch.follow(v32),v30]))
                    end
                end
            end
        end
        v11 .= 0
        for v33 = 1:v28
            for v34 = 1:v29
                v11[] += !isequal(v10[v34,v33],false)
            end
        end
        v12[] := (v11[] > (0.1 * (finch_size(v10,0) * finch_size(v10,1))))
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= !(v12[])
        return v10,v13,v12,v3,v0,v4,v5,v6,v1,v7,v8,v9,v2
    end
end)

# block kernel 21
# arguments: ##frontier#6190_alt#6216 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6190_use_dense#6224 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#6200 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6203 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#6208 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#6211 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier#6190 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#6190_alt#6216, ##frontier#6190_use_dense#6224, #frontier#6190, #frontier_alt#6200, #frontier_in_dense#6203, #visited_alt#6208, #visited_in_dense#6211, G, frontier, level, level_idx, visited
# reuses kernel_7c6abf61d4ed4b499ad4c565c7fc25c5

# block kernel 22
# arguments: #frontier_alt#6200 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#6190_alt#6216 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6203 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#6208 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#6211 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#6190 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#6190_alt#6216, #frontier#6190, #frontier_alt#6200, #frontier_in_dense#6203, #visited_alt#6208, #visited_in_dense#6211, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = 1
        v12 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_19ed23a529b54d389ea98ffce81db0a4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14)
        v10 .= false
        for v27 = 1:v11
            for v28 = 1:v12
                if !isequal(v0[v28,v27],false)
                    for v29 = 1:v14
                        if !isequal(Finch.and(Finch.and(v0[v28,v27],v1[v29,v28]),!(v2[Finch.follow(v29),v27])),false)
                            v10[v29,v27] |= Finch.and(Finch.and(v0[v28,v27],v1[v29,v28]),!(v2[Finch.follow(v29),v27]))
                        end
                    end
                end
            end
        end
        return v3,v10,v0,v4,v5,v6,v1,v7,v8,v9,v2
    end
end)

# block kernel 23
# arguments: ##frontier#6190_stored#6227 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6190 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#6190_alt#6216 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6200 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6203 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#6208 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#6211 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#6190_use_dense#6224 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6190_alt#6216, ##frontier#6190_use_dense#6224, #frontier#6190, #frontier_alt#6200, #frontier_in_dense#6203, #visited_alt#6208, #visited_in_dense#6211, G, frontier, level, level_idx, visited
# reuses kernel_a8a91eeacd9944388ed09468dca39f91

# block kernel 24
# arguments: #frontier#6190 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#6190_use_dense#6224 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#6200 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6203 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#6208 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#6211 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#6190_alt#6216 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#6190_alt#6216, ##frontier#6190_use_dense#6224, #frontier#6190, #frontier_alt#6200, #frontier_in_dense#6203, #visited_alt#6208, #visited_in_dense#6211, G, frontier, level, level_idx, visited
# reuses kernel_53c7bd6fa24b45e3a222aac8a22c06e4

# block kernel 25
# arguments: ##frontier#6190_use_dense#6224 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#6190_alt#6216 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#6190 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6200 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6203 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#6208 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#6211 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#6190_in_dense#6219 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6190_alt#6216, ##frontier#6190_in_dense#6219, #frontier#6190, #frontier_alt#6200, #frontier_in_dense#6203, #visited_alt#6208, #visited_in_dense#6211, G, frontier, level, level_idx, visited
# reuses kernel_77ca9d7b23e841dc9b809aa8a235a371

# block kernel 26
# arguments: level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#6190_alt#6216 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6190_in_dense#6219 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#6190 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6200 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6203 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#6208 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#6211 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#6190_alt#6216, ##frontier#6190_in_dense#6219, #frontier#6190, #frontier_alt#6200, #frontier_in_dense#6203, #visited_alt#6208, #visited_in_dense#6211, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_a330299496d1444f8f057db5da0b9fb0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v14,v15)
        for v28 = 1:v14
            for v29 = 1:v15
                v0[v29,v28] |= (v1[v29,v28] * v2[])
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v1,v0,v2,v11
    end
end)

# block kernel 27
# arguments: #visited_alt#6208 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#6190_alt#6216 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6190_in_dense#6219 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#6190 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6200 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6203 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #visited_use_dense#6214 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6190_alt#6216, ##frontier#6190_in_dense#6219, #frontier#6190, #frontier_alt#6200, #frontier_in_dense#6203, #visited_alt#6208, #visited_use_dense#6214, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_86c2174bea824a70ba15b689c24db6df(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v14,v15)
        for v28 = 1:v14
            for v29 = 1:v15
                v0[v29,v28] |= v1[v29,v28]
            end
        end
        v11[] := true
        return v2,v3,v4,v5,v6,v0,v11,v7,v1,v8,v9,v10
    end
end)

# block kernel 28
# arguments: visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#6190_alt#6216 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6190_in_dense#6219 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#6190 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6200 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6203 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#6208 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##frontier#6190_alt#6216, ##frontier#6190_in_dense#6219, #frontier#6190, #frontier_alt#6200, #frontier_in_dense#6203, #visited_alt#6208, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_43bec8039b6942ddaaa3e49d993a8d3d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v13,v14)
        for v27 = 1:v13
            for v28 = 1:v14
                if !isequal(v1[v28,v27],false)
                    v0[v28,v27] |= v1[v28,v27]
                end
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v1,v9,v10,v0
    end
end)

# block kernel 29
# arguments: #visited_stored#6215 :: FiberTensorFType(ElementLevelFType(fv=0.0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#6190_alt#6216 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6190_in_dense#6219 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#6190 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6200 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6203 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#6208 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #visited_use_dense#6214 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6190_alt#6216, ##frontier#6190_in_dense#6219, #frontier#6190, #frontier_alt#6200, #frontier_in_dense#6203, #visited_alt#6208, #visited_use_dense#6214, G, frontier, level, level_idx, visited
# reuses kernel_2fa3a16b2c3c40f0a698d31b1df9ad63

# block kernel 30
# arguments: visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#6190_alt#6216 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6190_in_dense#6219 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#6190 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6200 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6203 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_use_dense#6214 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #visited_alt#6208 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#6190_alt#6216, ##frontier#6190_in_dense#6219, #frontier#6190, #frontier_alt#6200, #frontier_in_dense#6203, #visited_alt#6208, #visited_use_dense#6214, G, frontier, level, level_idx, visited
# reuses kernel_20453be15c764bf79551be298cb5b03b

# block kernel 31
# arguments: #visited_use_dense#6214 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#6190_alt#6216 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6190_in_dense#6219 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#6190 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6200 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6203 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#6208 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#6211 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6190_alt#6216, ##frontier#6190_in_dense#6219, #frontier#6190, #frontier_alt#6200, #frontier_in_dense#6203, #visited_alt#6208, #visited_in_dense#6211, #visited_use_dense#6214, G, frontier, level, level_idx, visited
# reuses kernel_edd8294b77924f2eb26e300e7d3c780c

# block kernel 32
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #visited_alt#6208 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#6190 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6200 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6203 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_in_dense#6211 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#6190_alt#6216 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6190_nnz#6230 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#6190_use_dense#6228 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#6190_to_sparse#6229 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6190_alt#6216, ##frontier#6190_to_sparse#6229, ##frontier#6190_use_dense#6228, #frontier#6190, #frontier_alt#6200, #frontier_in_dense#6203, #visited_alt#6208, #visited_in_dense#6211, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = 1
        v15 = 1
        v17 = 1
        v28 = 1
        v29 = 1
    Finch.@finch_kernel function kernel_e160a53a4f02430da939c6472d2fd7a7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17,v28,v29)
        v10 .= false
        for v30 = 1:v14
            for v31 = 1:v15
                if !isequal(v0[v31,v30],false)
                    for v32 = 1:v17
                        v10[v32,v30] |= Finch.and(Finch.and(v0[v31,v30],v1[v32,v31]),!(v2[v32,v30]))
                    end
                end
            end
        end
        v11 .= 0
        for v33 = 1:v28
            for v34 = 1:v29
                v11[] += !isequal(v10[v34,v33],false)
            end
        end
        v12[] := (v11[] > (0.1 * (finch_size(v10,0) * finch_size(v10,1))))
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= !(v12[])
        return v10,v13,v12,v3,v4,v5,v2,v6,v1,v0,v7,v8,v9
    end
end)

# block kernel 33
# arguments: ##frontier#6190_alt#6216 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6190_use_dense#6228 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#6200 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6203 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#6208 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#6211 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier#6190 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#6190_alt#6216, ##frontier#6190_use_dense#6228, #frontier#6190, #frontier_alt#6200, #frontier_in_dense#6203, #visited_alt#6208, #visited_in_dense#6211, G, frontier, level, level_idx, visited
# reuses kernel_7c6abf61d4ed4b499ad4c565c7fc25c5

# block kernel 34
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #visited_alt#6208 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6190_alt#6216 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6200 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6203 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_in_dense#6211 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier#6190 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#6190_alt#6216, #frontier#6190, #frontier_alt#6200, #frontier_in_dense#6203, #visited_alt#6208, #visited_in_dense#6211, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = 1
        v12 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_509a5c947a674c7f8b36bf1d89b65d91(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14)
        v10 .= false
        for v27 = 1:v11
            for v28 = 1:v12
                if !isequal(v0[v28,v27],false)
                    for v29 = 1:v14
                        if !isequal(Finch.and(Finch.and(v0[v28,v27],v1[v29,v28]),!(v2[v29,v27])),false)
                            v10[v29,v27] |= Finch.and(Finch.and(v0[v28,v27],v1[v29,v28]),!(v2[v29,v27]))
                        end
                    end
                end
            end
        end
        return v3,v10,v4,v5,v2,v6,v1,v0,v7,v8,v9
    end
end)

# block kernel 35
# arguments: ##frontier#6190_stored#6231 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6190 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#6190_alt#6216 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6200 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6203 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#6208 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#6211 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#6190_use_dense#6228 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6190_alt#6216, ##frontier#6190_use_dense#6228, #frontier#6190, #frontier_alt#6200, #frontier_in_dense#6203, #visited_alt#6208, #visited_in_dense#6211, G, frontier, level, level_idx, visited
# reuses kernel_a8a91eeacd9944388ed09468dca39f91

# block kernel 36
# arguments: #frontier#6190 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#6190_use_dense#6228 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#6200 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6203 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#6208 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#6211 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#6190_alt#6216 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#6190_alt#6216, ##frontier#6190_use_dense#6228, #frontier#6190, #frontier_alt#6200, #frontier_in_dense#6203, #visited_alt#6208, #visited_in_dense#6211, G, frontier, level, level_idx, visited
# reuses kernel_53c7bd6fa24b45e3a222aac8a22c06e4

# block kernel 37
# arguments: ##frontier#6190_use_dense#6228 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#6190_alt#6216 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#6190 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6200 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6203 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#6208 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#6211 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#6190_in_dense#6219 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6190_alt#6216, ##frontier#6190_in_dense#6219, #frontier#6190, #frontier_alt#6200, #frontier_in_dense#6203, #visited_alt#6208, #visited_in_dense#6211, G, frontier, level, level_idx, visited
# reuses kernel_77ca9d7b23e841dc9b809aa8a235a371

# block kernel 38
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier#6190 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6200 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6203 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#6208 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#6211 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#6190_alt#6216 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6190_nnz#6234 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#6190_use_dense#6232 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#6190_to_sparse#6233 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6190_alt#6216, ##frontier#6190_to_sparse#6233, ##frontier#6190_use_dense#6232, #frontier#6190, #frontier_alt#6200, #frontier_in_dense#6203, #visited_alt#6208, #visited_in_dense#6211, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = 1
        v15 = 1
        v17 = 1
        v28 = 1
        v29 = 1
    Finch.@finch_kernel function kernel_8183eb89e8f64881aef39889c5d99f19(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17,v28,v29)
        v10 .= false
        for v30 = 1:v14
            for v31 = 1:v15
                if !isequal(v0[v31,v30],false)
                    for v32 = 1:v17
                        v10[v32,v30] |= Finch.and(Finch.and(v0[v31,v30],v1[v32,v31]),!(v2[Finch.follow(v32),v30]))
                    end
                end
            end
        end
        v11 .= 0
        for v33 = 1:v28
            for v34 = 1:v29
                v11[] += !isequal(v10[v34,v33],false)
            end
        end
        v12[] := (v11[] > (0.1 * (finch_size(v10,0) * finch_size(v10,1))))
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= !(v12[])
        return v10,v13,v12,v3,v4,v5,v6,v7,v1,v0,v8,v9,v2
    end
end)

# block kernel 39
# arguments: ##frontier#6190_alt#6216 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6190_use_dense#6232 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#6200 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6203 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#6208 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#6211 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier#6190 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#6190_alt#6216, ##frontier#6190_use_dense#6232, #frontier#6190, #frontier_alt#6200, #frontier_in_dense#6203, #visited_alt#6208, #visited_in_dense#6211, G, frontier, level, level_idx, visited
# reuses kernel_7c6abf61d4ed4b499ad4c565c7fc25c5

# block kernel 40
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#6190_alt#6216 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6200 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6203 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#6208 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#6211 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#6190 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#6190_alt#6216, #frontier#6190, #frontier_alt#6200, #frontier_in_dense#6203, #visited_alt#6208, #visited_in_dense#6211, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = 1
        v12 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_7c5382f7da0f4850b6fb92f73d04247c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14)
        v10 .= false
        for v27 = 1:v11
            for v28 = 1:v12
                if !isequal(v0[v28,v27],false)
                    for v29 = 1:v14
                        if !isequal(Finch.and(Finch.and(v0[v28,v27],v1[v29,v28]),!(v2[Finch.follow(v29),v27])),false)
                            v10[v29,v27] |= Finch.and(Finch.and(v0[v28,v27],v1[v29,v28]),!(v2[Finch.follow(v29),v27]))
                        end
                    end
                end
            end
        end
        return v3,v10,v4,v5,v6,v7,v1,v0,v8,v9,v2
    end
end)

# block kernel 41
# arguments: ##frontier#6190_stored#6235 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6190 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#6190_alt#6216 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6200 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6203 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#6208 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#6211 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#6190_use_dense#6232 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6190_alt#6216, ##frontier#6190_use_dense#6232, #frontier#6190, #frontier_alt#6200, #frontier_in_dense#6203, #visited_alt#6208, #visited_in_dense#6211, G, frontier, level, level_idx, visited
# reuses kernel_a8a91eeacd9944388ed09468dca39f91

# block kernel 42
# arguments: #frontier#6190 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#6190_use_dense#6232 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#6200 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6203 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#6208 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#6211 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#6190_alt#6216 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#6190_alt#6216, ##frontier#6190_use_dense#6232, #frontier#6190, #frontier_alt#6200, #frontier_in_dense#6203, #visited_alt#6208, #visited_in_dense#6211, G, frontier, level, level_idx, visited
# reuses kernel_53c7bd6fa24b45e3a222aac8a22c06e4

# block kernel 43
# arguments: ##frontier#6190_use_dense#6232 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#6190_alt#6216 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#6190 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6200 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6203 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#6208 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#6211 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#6190_in_dense#6219 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6190_alt#6216, ##frontier#6190_in_dense#6219, #frontier#6190, #frontier_alt#6200, #frontier_in_dense#6203, #visited_alt#6208, #visited_in_dense#6211, G, frontier, level, level_idx, visited
# reuses kernel_77ca9d7b23e841dc9b809aa8a235a371

# block kernel 44
# arguments: ##frontier#6190_alt#6216 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6190_in_dense#6219 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#6190 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #visited_alt#6208 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#6211 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6200 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_nnz#6206 :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_use_dense#6204 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#6205 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6190_alt#6216, ##frontier#6190_in_dense#6219, #frontier#6190, #frontier_alt#6200, #frontier_to_sparse#6205, #frontier_use_dense#6204, #visited_alt#6208, #visited_in_dense#6211, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_57a8abb07b714456b5b2c3c072655ef5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v10 .= false
        for v30 = 1:v14
            for v31 = 1:v15
                v10[v31,v30] <<Finch.initwrite(false)>>= v0[v31,v30]
            end
        end
        v11 .= 0
        for v32 = 1:v14
            for v33 = 1:v15
                v11[] += !isequal(v0[v33,v32],false)
            end
        end
        v12[] := (v11[] > (0.1 * (finch_size(v10,0) * finch_size(v10,1))))
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= !(v12[])
        return v0,v1,v2,v10,v13,v12,v3,v4,v5,v6,v7,v8,v9
    end
end)

# block kernel 45
# arguments: ##frontier#6190_alt#6216 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6190_in_dense#6219 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#6190 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6200 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#6204 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#6208 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#6211 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#6190_alt#6216, ##frontier#6190_in_dense#6219, #frontier#6190, #frontier_alt#6200, #frontier_use_dense#6204, #visited_alt#6208, #visited_in_dense#6211, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_94614a668086411e81e5b1459570391b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v11 .= false
        for v28 = 1:v12
            for v29 = 1:v13
                if !isequal(v0[v29,v28],false)
                    v11[v29,v28] <<Finch.initwrite(false)>>= v0[v29,v28]
                end
            end
        end
        return v0,v1,v2,v3,v4,v5,v6,v7,v11,v8,v9,v10
    end
end)

# block kernel 46
# arguments: ##frontier#6190_alt#6216 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6190_in_dense#6219 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#6190 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6200 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_alt#6208 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#6211 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#6190_alt#6216, ##frontier#6190_in_dense#6219, #frontier#6190, #frontier_alt#6200, #visited_alt#6208, #visited_in_dense#6211, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_3c7401217b954c0b97ee3aef633c44cc(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v10 .= false
        for v27 = 1:v11
            for v28 = 1:v12
                if !isequal(v0[v28,v27],false)
                    v10[v28,v27] <<Finch.initwrite(false)>>= v0[v28,v27]
                end
            end
        end
        return v0,v1,v2,v3,v4,v5,v6,v10,v7,v8,v9
    end
end)

# block kernel 47
# arguments: #frontier_stored#6207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#6190_alt#6216 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6190_in_dense#6219 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#6190 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6200 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_alt#6208 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#6211 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#6204 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6190_alt#6216, ##frontier#6190_in_dense#6219, #frontier#6190, #frontier_alt#6200, #frontier_use_dense#6204, #visited_alt#6208, #visited_in_dense#6211, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_173c7af2886c43c58b2852175911c764(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12[] := (v0[] > (0.1 * finch_size(v1,1)))
        return v2,v3,v4,v5,v12,v6,v7,v8,v1,v9,v10,v11
    end
end)

# block kernel 48
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#6190_alt#6216 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6190_in_dense#6219 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#6190 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#6204 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#6208 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#6211 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6200 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#6190_alt#6216, ##frontier#6190_in_dense#6219, #frontier#6190, #frontier_alt#6200, #frontier_use_dense#6204, #visited_alt#6208, #visited_in_dense#6211, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_3c2e4b3d73024600bfce5e5ad605ee96(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v11 .= false
        for v28 = 1:v12
            for v29 = 1:v13
                v11[v29,v28] <<Finch.initwrite(false)>>= v0[v29,v28]
            end
        end
        return v1,v2,v3,v11,v4,v5,v6,v7,v0,v8,v9,v10
    end
end)

# block kernel 49
# arguments: #frontier#6190 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#6190_alt#6216 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6190_in_dense#6219 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#6208 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#6211 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6200 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_nnz#6206 :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_use_dense#6204 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#6205 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6190_alt#6216, ##frontier#6190_in_dense#6219, #frontier#6190, #frontier_alt#6200, #frontier_to_sparse#6205, #frontier_use_dense#6204, #visited_alt#6208, #visited_in_dense#6211, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = 1
        v15 = 1
        v28 = 1
        v29 = 1
    Finch.@finch_kernel function kernel_c12ad388aed9406ead3934099b516c07(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v28,v29)
        v10 .= false
        for v30 = 1:v14
            for v31 = 1:v15
                v10[v31,v30] <<Finch.initwrite(false)>>= v0[v31,v30]
            end
        end
        v11 .= 0
        for v32 = 1:v28
            for v33 = 1:v29
                v11[] += !isequal(v10[v33,v32],false)
            end
        end
        v12[] := (v11[] > (0.1 * (finch_size(v10,0) * finch_size(v10,1))))
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= !(v12[])
        return v1,v2,v0,v10,v13,v12,v3,v4,v5,v6,v7,v8,v9
    end
end)

# block kernel 50
# arguments: #frontier_alt#6200 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6190_alt#6216 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6190_in_dense#6219 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#6190 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#6204 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#6208 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#6211 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#6190_alt#6216, ##frontier#6190_in_dense#6219, #frontier#6190, #frontier_alt#6200, #frontier_use_dense#6204, #visited_alt#6208, #visited_in_dense#6211, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_8e101b06419e4fe4b684aad6237a76b0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v11 .= false
        for v28 = 1:v12
            for v29 = 1:v13
                if !isequal(v0[v29,v28],false)
                    v11[v29,v28] <<Finch.initwrite(false)>>= v0[v29,v28]
                end
            end
        end
        return v1,v2,v3,v0,v4,v5,v6,v7,v11,v8,v9,v10
    end
end)

# block kernel 51
# arguments: #frontier#6190 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#6190_alt#6216 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6190_in_dense#6219 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#6200 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_alt#6208 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#6211 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#6190_alt#6216, ##frontier#6190_in_dense#6219, #frontier#6190, #frontier_alt#6200, #visited_alt#6208, #visited_in_dense#6211, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_08faec586195419ea396b15b1853bf00(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v10 .= false
        for v27 = 1:v11
            for v28 = 1:v12
                if !isequal(v0[v28,v27],false)
                    v10[v28,v27] <<Finch.initwrite(false)>>= v0[v28,v27]
                end
            end
        end
        return v1,v2,v0,v3,v4,v5,v6,v10,v7,v8,v9
    end
end)

# block kernel 52
# arguments: #frontier_stored#6207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#6190_alt#6216 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6190_in_dense#6219 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#6190 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6200 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_alt#6208 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#6211 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#6204 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6190_alt#6216, ##frontier#6190_in_dense#6219, #frontier#6190, #frontier_alt#6200, #frontier_use_dense#6204, #visited_alt#6208, #visited_in_dense#6211, G, frontier, level, level_idx, visited
# reuses kernel_173c7af2886c43c58b2852175911c764

# block kernel 53
# arguments: #frontier#6190 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#6190_alt#6216 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6190_in_dense#6219 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_use_dense#6204 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#6208 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#6211 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6200 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#6190_alt#6216, ##frontier#6190_in_dense#6219, #frontier#6190, #frontier_alt#6200, #frontier_use_dense#6204, #visited_alt#6208, #visited_in_dense#6211, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_017bff0915eb44799f0a32bdafa2c13a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v11 .= false
        for v28 = 1:v12
            for v29 = 1:v13
                v11[v29,v28] <<Finch.initwrite(false)>>= v0[v29,v28]
            end
        end
        return v1,v2,v0,v11,v3,v4,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 54
# arguments: #frontier_use_dense#6204 :: FiberTensorFType(ElementLevelFType(fv=False)), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#6190_alt#6216 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6190_in_dense#6219 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#6190 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6200 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_alt#6208 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#6211 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6203 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6190_alt#6216, ##frontier#6190_in_dense#6219, #frontier#6190, #frontier_alt#6200, #frontier_in_dense#6203, #frontier_use_dense#6204, #visited_alt#6208, #visited_in_dense#6211, G, frontier, level, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_c84c5c056445468b8a212402debf4896(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= v0[]
        v1[] += 1
        return v2,v3,v4,v5,v12,v0,v6,v7,v8,v9,v10,v1,v11
    end
end)

# block kernel 55
# arguments: #frontier_alt#6200 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6190_alt#6216 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6190_in_dense#6219 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#6190 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6203 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#6208 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#6211 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6190_alt#6216, ##frontier#6190_in_dense#6219, #frontier#6190, #frontier_alt#6200, #frontier_in_dense#6203, #visited_alt#6208, #visited_in_dense#6211, G, frontier, level, level_idx, nonempty, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_dbea2f3cad244c06b67a2fd5e16c1d02(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v12 .= false
        for v29 = 1:v13
            for v30 = 1:v14
                v12[] |= v0[v30,v29]
            end
        end
        return v1,v2,v3,v0,v4,v5,v6,v7,v8,v9,v10,v12,v11
    end
end)

# block kernel 56
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#6190_alt#6216 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6190_in_dense#6219 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier#6190 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#6200 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#6203 :: FiberTensorFType(ElementLevelFType(fv=False)), #visited_alt#6208 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #visited_in_dense#6211 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6190_alt#6216, ##frontier#6190_in_dense#6219, #frontier#6190, #frontier_alt#6200, #frontier_in_dense#6203, #visited_alt#6208, #visited_in_dense#6211, G, frontier, level, level_idx, nonempty, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_251abbe352604c62adae63b2275d8a1a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v12 .= false
        for v29 = 1:v13
            for v30 = 1:v14
                v12[] |= v0[v30,v29]
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v0,v9,v10,v12,v11
    end
end)

glam_alloc_1() = Finch.Tensor(Finch.ElementLevel(0, Vector{Int64}(undef, 1)))
const GLAM_POOL_1 = glam_pool(typeof(glam_alloc_1()))
glam_alloc_2(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Vector{Bool}(undef, d1 * d2)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), zeros(Bool, d1 * d2), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_2 = glam_pool(typeof(glam_alloc_2(1, 1)))
glam_alloc_3() = Finch.Tensor(Finch.ElementLevel(false, Vector{Bool}(undef, 1)))
const GLAM_POOL_3 = glam_pool(typeof(glam_alloc_3()))
glam_alloc_4(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Vector{Bool}(undef, d1 * d2)), d2), d1))
const GLAM_POOL_4 = glam_pool(typeof(glam_alloc_4(1, 1)))

function multi_source_bfs(G, S)
    local _init_arg_6193, _init_arg_6194, level, _init_arg_6195, _init_arg_6196, visited, frontier, level_idx, nonempty, _init_arg_6197, _init_arg_6198, _frontier_6190, _init_arg_6201, _init_arg_6202, _frontier_alt_6200, _frontier_in_dense_6203, _init_arg_6209, _init_arg_6210, _visited_alt_6208, _visited_in_dense_6211, _init_arg_6217, _init_arg_6218, __frontier_6190_alt_6216, __frontier_6190_in_dense_6219, _visited_use_dense_6212, _visited_stored_6213, __frontier_6190_nnz_6222, __frontier_6190_use_dense_6220, __frontier_6190_to_sparse_6221, __frontier_6190_stored_6223, __frontier_6190_nnz_6226, __frontier_6190_use_dense_6224, __frontier_6190_to_sparse_6225, __frontier_6190_stored_6227, _visited_use_dense_6214, _visited_stored_6215, __frontier_6190_nnz_6230, __frontier_6190_use_dense_6228, __frontier_6190_to_sparse_6229, __frontier_6190_stored_6231, __frontier_6190_nnz_6234, __frontier_6190_use_dense_6232, __frontier_6190_to_sparse_6233, __frontier_6190_stored_6235, _frontier_nnz_6206, _frontier_use_dense_6204, _frontier_to_sparse_6205, _frontier_stored_6207
    glam_args = (G, S, )
    _init_arg_6193 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_6194 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_6193, _init_arg_6194, G, S, ) = kernel_f49cd9b1d3db4307bcc1bf2ed0b318c1(S, G, _init_arg_6193, _init_arg_6194)
    level = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, fill(Int64(0), Int(_init_arg_6193[]) * Int(_init_arg_6194[]))), Int(_init_arg_6194[])), Int(_init_arg_6193[])))
    _init_arg_6193 = glam_release!(_init_arg_6193, glam_args)
    _init_arg_6194 = glam_release!(_init_arg_6194, glam_args)
    _init_arg_6195 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_6196 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_6195, _init_arg_6196, G, S, level, ) = kernel_b7670b9b12d24a7fba90764715ee4d52(S, G, level, _init_arg_6195, _init_arg_6196)
    visited = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_6195[]) * Int(_init_arg_6196[]))), Int(_init_arg_6196[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_6195[]) + 1)), zeros(Bool, Int(_init_arg_6195[]) * Int(_init_arg_6196[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_6195[])))
    _init_arg_6195 = glam_release!(_init_arg_6195, glam_args)
    _init_arg_6196 = glam_release!(_init_arg_6196, glam_args)
    frontier = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(S, 0), finch_size(S, 1), ))
    level_idx = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    _init_arg_6197 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_6198 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_6197, _init_arg_6198, G, frontier, level, level_idx, nonempty, visited, ) = kernel_e1ed0d5de3a3488a895799725db77ac0(S, G, level, visited, frontier, level_idx, nonempty, _init_arg_6197, _init_arg_6198, finch_size(S, 0), finch_size(S, 1), finch_size(frontier, 0), finch_size(frontier, 1))
    _frontier_6190 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_6197[]) * Int(_init_arg_6198[]))), Int(_init_arg_6198[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_6197[]) + 1)), zeros(Bool, Int(_init_arg_6197[]) * Int(_init_arg_6198[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_6197[])))
    _init_arg_6197 = glam_release!(_init_arg_6197, glam_args)
    _init_arg_6198 = glam_release!(_init_arg_6198, glam_args)
    _init_arg_6201 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_6202 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_frontier_6190, _init_arg_6201, _init_arg_6202, G, frontier, level, level_idx, nonempty, visited, ) = kernel_8e24676891e84dd8ac1647e09f6a7c7e(frontier, _frontier_6190, G, level, level_idx, nonempty, visited, _init_arg_6201, _init_arg_6202)
    _frontier_alt_6200 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_6201[]) * Int(_init_arg_6202[]))), Int(_init_arg_6202[])), Int(_init_arg_6201[])))
    _init_arg_6201 = glam_release!(_init_arg_6201, glam_args)
    _init_arg_6202 = glam_release!(_init_arg_6202, glam_args)
    _frontier_in_dense_6203 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    _init_arg_6209 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_6210 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_frontier_6190, _frontier_alt_6200, _frontier_in_dense_6203, _init_arg_6209, _init_arg_6210, G, frontier, level, level_idx, nonempty, visited, ) = kernel_c7b48660596a462db241d63cee460887(visited, _frontier_6190, _frontier_alt_6200, G, frontier, level, level_idx, nonempty, _frontier_in_dense_6203, _init_arg_6209, _init_arg_6210)
    _visited_alt_6208 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_6209[]) * Int(_init_arg_6210[]))), Int(_init_arg_6210[])), Int(_init_arg_6209[])))
    _init_arg_6209 = glam_release!(_init_arg_6209, glam_args)
    _init_arg_6210 = glam_release!(_init_arg_6210, glam_args)
    _visited_in_dense_6211 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    _init_arg_6217 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_6218 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_frontier_alt_6200, _frontier_in_dense_6203, _init_arg_6217, _init_arg_6218, _visited_alt_6208, _visited_in_dense_6211, G, frontier, level, level_idx, nonempty, visited, ) = kernel_241a0ed53fd347beb94922fec4c54a30(_frontier_6190, _frontier_alt_6200, _frontier_in_dense_6203, _visited_alt_6208, G, frontier, level, level_idx, nonempty, visited, _visited_in_dense_6211, _init_arg_6217, _init_arg_6218)
    _frontier_6190 = glam_release!(_frontier_6190, glam_args)
    __frontier_6190_alt_6216 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_6217[]) * Int(_init_arg_6218[]))), Int(_init_arg_6218[])), Int(_init_arg_6217[])))
    _init_arg_6217 = glam_release!(_init_arg_6217, glam_args)
    _init_arg_6218 = glam_release!(_init_arg_6218, glam_args)
    __frontier_6190_in_dense_6219 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__frontier_6190_alt_6216, __frontier_6190_in_dense_6219, _frontier_alt_6200, _frontier_in_dense_6203, _visited_alt_6208, _visited_in_dense_6211, G, frontier, level, level_idx, nonempty, visited, ) = kernel_ed20e1f819424fee928de512647704f2(__frontier_6190_alt_6216, _frontier_alt_6200, _frontier_in_dense_6203, _visited_alt_6208, _visited_in_dense_6211, G, frontier, level, level_idx, nonempty, visited, __frontier_6190_in_dense_6219)
    while nonempty[]
        nonempty = glam_release!(nonempty, glam_args)
        _frontier_6190 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(level, 0), finch_size(level, 1), ))
        nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (__frontier_6190_alt_6216, __frontier_6190_in_dense_6219, _frontier_6190, _frontier_alt_6200, _frontier_in_dense_6203, _visited_alt_6208, _visited_in_dense_6211, G, frontier, level, level_idx, nonempty, visited, ) = kernel_5822063fb8b1431280c4c7bebef71679(level, frontier, level_idx, visited, G, __frontier_6190_alt_6216, __frontier_6190_in_dense_6219, _frontier_alt_6200, _frontier_in_dense_6203, _visited_alt_6208, _visited_in_dense_6211, _frontier_6190, nonempty, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1), finch_size(_frontier_6190, 0), finch_size(_frontier_6190, 1))
        while nonempty[]
            nonempty = glam_release!(nonempty, glam_args)
            if _frontier_in_dense_6203[]
                (__frontier_6190_alt_6216, __frontier_6190_in_dense_6219, _frontier_6190, _frontier_alt_6200, _frontier_in_dense_6203, _visited_alt_6208, _visited_in_dense_6211, G, frontier, level, level_idx, visited, ) = kernel_e83ad772efaf47d2a896d31e09ad3269(level, _frontier_alt_6200, level_idx, __frontier_6190_alt_6216, __frontier_6190_in_dense_6219, _frontier_6190, _frontier_in_dense_6203, _visited_alt_6208, _visited_in_dense_6211, G, frontier, visited, finch_size(_frontier_alt_6200, 0), finch_size(_frontier_alt_6200, 1))
                if _visited_in_dense_6211[]
                    _visited_in_dense_6211 = glam_release!(_visited_in_dense_6211, glam_args)
                    _visited_use_dense_6212 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_6190_alt_6216, __frontier_6190_in_dense_6219, _frontier_6190, _frontier_alt_6200, _frontier_in_dense_6203, _visited_alt_6208, _visited_use_dense_6212, G, frontier, level, level_idx, visited, ) = kernel_ba3d0f7785dd4afb8cca4c98efd9cb39(_visited_alt_6208, _frontier_alt_6200, __frontier_6190_alt_6216, __frontier_6190_in_dense_6219, _frontier_6190, _frontier_in_dense_6203, G, frontier, level, level_idx, visited, _visited_use_dense_6212, finch_size(_frontier_alt_6200, 0), finch_size(_frontier_alt_6200, 1))
                else
                    _visited_in_dense_6211 = glam_release!(_visited_in_dense_6211, glam_args)
                    (__frontier_6190_alt_6216, __frontier_6190_in_dense_6219, _frontier_6190, _frontier_alt_6200, _frontier_in_dense_6203, _visited_alt_6208, G, frontier, level, level_idx, visited, ) = kernel_92b4104b28ff47a2bcaa9a132dcfd16a(visited, _frontier_alt_6200, __frontier_6190_alt_6216, __frontier_6190_in_dense_6219, _frontier_6190, _frontier_in_dense_6203, _visited_alt_6208, G, frontier, level, level_idx, finch_size(_frontier_alt_6200, 0), finch_size(_frontier_alt_6200, 1))
                    _visited_stored_6213 = glam_dimension_size(visited, 1)
                    _visited_use_dense_6212 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_6190_alt_6216, __frontier_6190_in_dense_6219, _frontier_6190, _frontier_alt_6200, _frontier_in_dense_6203, _visited_alt_6208, _visited_use_dense_6212, G, frontier, level, level_idx, visited, ) = kernel_2fa3a16b2c3c40f0a698d31b1df9ad63(_visited_stored_6213, visited, __frontier_6190_alt_6216, __frontier_6190_in_dense_6219, _frontier_6190, _frontier_alt_6200, _frontier_in_dense_6203, _visited_alt_6208, G, frontier, level, level_idx, _visited_use_dense_6212)
                    _visited_stored_6213 = glam_release!(_visited_stored_6213, glam_args)
                    if _visited_use_dense_6212[]
                        _visited_alt_6208 = glam_release!(_visited_alt_6208, glam_args)
                        _visited_alt_6208 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(visited, 0), finch_size(visited, 1), ))
                        (__frontier_6190_alt_6216, __frontier_6190_in_dense_6219, _frontier_6190, _frontier_alt_6200, _frontier_in_dense_6203, _visited_alt_6208, _visited_use_dense_6212, G, frontier, level, level_idx, visited, ) = kernel_20453be15c764bf79551be298cb5b03b(visited, __frontier_6190_alt_6216, __frontier_6190_in_dense_6219, _frontier_6190, _frontier_alt_6200, _frontier_in_dense_6203, _visited_use_dense_6212, G, frontier, level, level_idx, _visited_alt_6208, finch_size(visited, 0), finch_size(visited, 1))
                    end
                end
                _visited_in_dense_6211 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_6190_alt_6216, __frontier_6190_in_dense_6219, _frontier_6190, _frontier_alt_6200, _frontier_in_dense_6203, _visited_alt_6208, _visited_in_dense_6211, _visited_use_dense_6212, G, frontier, level, level_idx, visited, ) = kernel_edd8294b77924f2eb26e300e7d3c780c(_visited_use_dense_6212, __frontier_6190_alt_6216, __frontier_6190_in_dense_6219, _frontier_6190, _frontier_alt_6200, _frontier_in_dense_6203, _visited_alt_6208, G, frontier, level, level_idx, visited, _visited_in_dense_6211)
                if _visited_use_dense_6212[]
                    _visited_use_dense_6212 = glam_release!(_visited_use_dense_6212, glam_args)
                    if __frontier_6190_in_dense_6219[]
                        __frontier_6190_in_dense_6219 = glam_release!(__frontier_6190_in_dense_6219, glam_args)
                        __frontier_6190_alt_6216 = glam_release!(__frontier_6190_alt_6216, glam_args)
                        __frontier_6190_alt_6216 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_alt_6200, 0), finch_size(G, 1), ))
                        __frontier_6190_nnz_6222 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        __frontier_6190_use_dense_6220 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_6190_to_sparse_6221 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__frontier_6190_alt_6216, __frontier_6190_to_sparse_6221, __frontier_6190_use_dense_6220, _frontier_6190, _frontier_alt_6200, _frontier_in_dense_6203, _visited_alt_6208, _visited_in_dense_6211, G, frontier, level, level_idx, visited, ) = kernel_2018dcd2b2494fe690882cc652116552(_frontier_alt_6200, G, _visited_alt_6208, _frontier_6190, _frontier_in_dense_6203, _visited_in_dense_6211, frontier, level, level_idx, visited, __frontier_6190_alt_6216, __frontier_6190_nnz_6222, __frontier_6190_use_dense_6220, __frontier_6190_to_sparse_6221, finch_size(_frontier_alt_6200, 0), finch_size(_frontier_alt_6200, 1), finch_size(G, 1), finch_size(__frontier_6190_alt_6216, 0), finch_size(__frontier_6190_alt_6216, 1))
                        __frontier_6190_nnz_6222 = glam_release!(__frontier_6190_nnz_6222, glam_args)
                        if __frontier_6190_to_sparse_6221[]
                            __frontier_6190_to_sparse_6221 = glam_release!(__frontier_6190_to_sparse_6221, glam_args)
                            _frontier_6190 = glam_release!(_frontier_6190, glam_args)
                            _frontier_6190 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__frontier_6190_alt_6216, 0), finch_size(__frontier_6190_alt_6216, 1), ))
                            (__frontier_6190_alt_6216, __frontier_6190_use_dense_6220, _frontier_6190, _frontier_alt_6200, _frontier_in_dense_6203, _visited_alt_6208, _visited_in_dense_6211, G, frontier, level, level_idx, visited, ) = kernel_7c6abf61d4ed4b499ad4c565c7fc25c5(__frontier_6190_alt_6216, __frontier_6190_use_dense_6220, _frontier_alt_6200, _frontier_in_dense_6203, _visited_alt_6208, _visited_in_dense_6211, G, frontier, level, level_idx, visited, _frontier_6190, finch_size(__frontier_6190_alt_6216, 0), finch_size(__frontier_6190_alt_6216, 1))
                        else
                            __frontier_6190_to_sparse_6221 = glam_release!(__frontier_6190_to_sparse_6221, glam_args)
                        end
                    else
                        __frontier_6190_in_dense_6219 = glam_release!(__frontier_6190_in_dense_6219, glam_args)
                        _frontier_6190 = glam_release!(_frontier_6190, glam_args)
                        _frontier_6190 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_frontier_alt_6200, 0), finch_size(G, 1), ))
                        (__frontier_6190_alt_6216, _frontier_6190, _frontier_alt_6200, _frontier_in_dense_6203, _visited_alt_6208, _visited_in_dense_6211, G, frontier, level, level_idx, visited, ) = kernel_58d52dd1749f495ea5b6ba4f0ff7a3db(_frontier_alt_6200, G, _visited_alt_6208, __frontier_6190_alt_6216, _frontier_in_dense_6203, _visited_in_dense_6211, frontier, level, level_idx, visited, _frontier_6190, finch_size(_frontier_alt_6200, 0), finch_size(_frontier_alt_6200, 1), finch_size(G, 1))
                        __frontier_6190_stored_6223 = glam_dimension_size(_frontier_6190, 1)
                        __frontier_6190_use_dense_6220 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__frontier_6190_alt_6216, __frontier_6190_use_dense_6220, _frontier_6190, _frontier_alt_6200, _frontier_in_dense_6203, _visited_alt_6208, _visited_in_dense_6211, G, frontier, level, level_idx, visited, ) = kernel_a8a91eeacd9944388ed09468dca39f91(__frontier_6190_stored_6223, _frontier_6190, __frontier_6190_alt_6216, _frontier_alt_6200, _frontier_in_dense_6203, _visited_alt_6208, _visited_in_dense_6211, G, frontier, level, level_idx, visited, __frontier_6190_use_dense_6220)
                        __frontier_6190_stored_6223 = glam_release!(__frontier_6190_stored_6223, glam_args)
                        if __frontier_6190_use_dense_6220[]
                            __frontier_6190_alt_6216 = glam_release!(__frontier_6190_alt_6216, glam_args)
                            __frontier_6190_alt_6216 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_6190, 0), finch_size(_frontier_6190, 1), ))
                            (__frontier_6190_alt_6216, __frontier_6190_use_dense_6220, _frontier_6190, _frontier_alt_6200, _frontier_in_dense_6203, _visited_alt_6208, _visited_in_dense_6211, G, frontier, level, level_idx, visited, ) = kernel_53c7bd6fa24b45e3a222aac8a22c06e4(_frontier_6190, __frontier_6190_use_dense_6220, _frontier_alt_6200, _frontier_in_dense_6203, _visited_alt_6208, _visited_in_dense_6211, G, frontier, level, level_idx, visited, __frontier_6190_alt_6216, finch_size(_frontier_6190, 0), finch_size(_frontier_6190, 1))
                        end
                    end
                    __frontier_6190_in_dense_6219 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_6190_alt_6216, __frontier_6190_in_dense_6219, _frontier_6190, _frontier_alt_6200, _frontier_in_dense_6203, _visited_alt_6208, _visited_in_dense_6211, G, frontier, level, level_idx, visited, ) = kernel_77ca9d7b23e841dc9b809aa8a235a371(__frontier_6190_use_dense_6220, __frontier_6190_alt_6216, _frontier_6190, _frontier_alt_6200, _frontier_in_dense_6203, _visited_alt_6208, _visited_in_dense_6211, G, frontier, level, level_idx, visited, __frontier_6190_in_dense_6219)
                    __frontier_6190_use_dense_6220 = glam_release!(__frontier_6190_use_dense_6220, glam_args)
                else
                    _visited_use_dense_6212 = glam_release!(_visited_use_dense_6212, glam_args)
                    if __frontier_6190_in_dense_6219[]
                        __frontier_6190_in_dense_6219 = glam_release!(__frontier_6190_in_dense_6219, glam_args)
                        __frontier_6190_alt_6216 = glam_release!(__frontier_6190_alt_6216, glam_args)
                        __frontier_6190_alt_6216 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_alt_6200, 0), finch_size(G, 1), ))
                        __frontier_6190_nnz_6226 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        __frontier_6190_use_dense_6224 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_6190_to_sparse_6225 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__frontier_6190_alt_6216, __frontier_6190_to_sparse_6225, __frontier_6190_use_dense_6224, _frontier_6190, _frontier_alt_6200, _frontier_in_dense_6203, _visited_alt_6208, _visited_in_dense_6211, G, frontier, level, level_idx, visited, ) = kernel_684bada16f6946a7abf3b1b102dcdbce(_frontier_alt_6200, G, visited, _frontier_6190, _frontier_in_dense_6203, _visited_alt_6208, _visited_in_dense_6211, frontier, level, level_idx, __frontier_6190_alt_6216, __frontier_6190_nnz_6226, __frontier_6190_use_dense_6224, __frontier_6190_to_sparse_6225, finch_size(_frontier_alt_6200, 0), finch_size(_frontier_alt_6200, 1), finch_size(G, 1), finch_size(__frontier_6190_alt_6216, 0), finch_size(__frontier_6190_alt_6216, 1))
                        __frontier_6190_nnz_6226 = glam_release!(__frontier_6190_nnz_6226, glam_args)
                        if __frontier_6190_to_sparse_6225[]
                            __frontier_6190_to_sparse_6225 = glam_release!(__frontier_6190_to_sparse_6225, glam_args)
                            _frontier_6190 = glam_release!(_frontier_6190, glam_args)
                            _frontier_6190 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__frontier_6190_alt_6216, 0), finch_size(__frontier_6190_alt_6216, 1), ))
                            (__frontier_6190_alt_6216, __frontier_6190_use_dense_6224, _frontier_6190, _frontier_alt_6200, _frontier_in_dense_6203, _visited_alt_6208, _visited_in_dense_6211, G, frontier, level, level_idx, visited, ) = kernel_7c6abf61d4ed4b499ad4c565c7fc25c5(__frontier_6190_alt_6216, __frontier_6190_use_dense_6224, _frontier_alt_6200, _frontier_in_dense_6203, _visited_alt_6208, _visited_in_dense_6211, G, frontier, level, level_idx, visited, _frontier_6190, finch_size(__frontier_6190_alt_6216, 0), finch_size(__frontier_6190_alt_6216, 1))
                        else
                            __frontier_6190_to_sparse_6225 = glam_release!(__frontier_6190_to_sparse_6225, glam_args)
                        end
                    else
                        __frontier_6190_in_dense_6219 = glam_release!(__frontier_6190_in_dense_6219, glam_args)
                        _frontier_6190 = glam_release!(_frontier_6190, glam_args)
                        _frontier_6190 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_frontier_alt_6200, 0), finch_size(G, 1), ))
                        (__frontier_6190_alt_6216, _frontier_6190, _frontier_alt_6200, _frontier_in_dense_6203, _visited_alt_6208, _visited_in_dense_6211, G, frontier, level, level_idx, visited, ) = kernel_19ed23a529b54d389ea98ffce81db0a4(_frontier_alt_6200, G, visited, __frontier_6190_alt_6216, _frontier_in_dense_6203, _visited_alt_6208, _visited_in_dense_6211, frontier, level, level_idx, _frontier_6190, finch_size(_frontier_alt_6200, 0), finch_size(_frontier_alt_6200, 1), finch_size(G, 1))
                        __frontier_6190_stored_6227 = glam_dimension_size(_frontier_6190, 1)
                        __frontier_6190_use_dense_6224 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__frontier_6190_alt_6216, __frontier_6190_use_dense_6224, _frontier_6190, _frontier_alt_6200, _frontier_in_dense_6203, _visited_alt_6208, _visited_in_dense_6211, G, frontier, level, level_idx, visited, ) = kernel_a8a91eeacd9944388ed09468dca39f91(__frontier_6190_stored_6227, _frontier_6190, __frontier_6190_alt_6216, _frontier_alt_6200, _frontier_in_dense_6203, _visited_alt_6208, _visited_in_dense_6211, G, frontier, level, level_idx, visited, __frontier_6190_use_dense_6224)
                        __frontier_6190_stored_6227 = glam_release!(__frontier_6190_stored_6227, glam_args)
                        if __frontier_6190_use_dense_6224[]
                            __frontier_6190_alt_6216 = glam_release!(__frontier_6190_alt_6216, glam_args)
                            __frontier_6190_alt_6216 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_6190, 0), finch_size(_frontier_6190, 1), ))
                            (__frontier_6190_alt_6216, __frontier_6190_use_dense_6224, _frontier_6190, _frontier_alt_6200, _frontier_in_dense_6203, _visited_alt_6208, _visited_in_dense_6211, G, frontier, level, level_idx, visited, ) = kernel_53c7bd6fa24b45e3a222aac8a22c06e4(_frontier_6190, __frontier_6190_use_dense_6224, _frontier_alt_6200, _frontier_in_dense_6203, _visited_alt_6208, _visited_in_dense_6211, G, frontier, level, level_idx, visited, __frontier_6190_alt_6216, finch_size(_frontier_6190, 0), finch_size(_frontier_6190, 1))
                        end
                    end
                    __frontier_6190_in_dense_6219 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_6190_alt_6216, __frontier_6190_in_dense_6219, _frontier_6190, _frontier_alt_6200, _frontier_in_dense_6203, _visited_alt_6208, _visited_in_dense_6211, G, frontier, level, level_idx, visited, ) = kernel_77ca9d7b23e841dc9b809aa8a235a371(__frontier_6190_use_dense_6224, __frontier_6190_alt_6216, _frontier_6190, _frontier_alt_6200, _frontier_in_dense_6203, _visited_alt_6208, _visited_in_dense_6211, G, frontier, level, level_idx, visited, __frontier_6190_in_dense_6219)
                    __frontier_6190_use_dense_6224 = glam_release!(__frontier_6190_use_dense_6224, glam_args)
                end
            else
                (__frontier_6190_alt_6216, __frontier_6190_in_dense_6219, _frontier_6190, _frontier_alt_6200, _frontier_in_dense_6203, _visited_alt_6208, _visited_in_dense_6211, G, frontier, level, level_idx, visited, ) = kernel_a330299496d1444f8f057db5da0b9fb0(level, frontier, level_idx, __frontier_6190_alt_6216, __frontier_6190_in_dense_6219, _frontier_6190, _frontier_alt_6200, _frontier_in_dense_6203, _visited_alt_6208, _visited_in_dense_6211, G, visited, finch_size(frontier, 0), finch_size(frontier, 1))
                if _visited_in_dense_6211[]
                    _visited_in_dense_6211 = glam_release!(_visited_in_dense_6211, glam_args)
                    _visited_use_dense_6214 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_6190_alt_6216, __frontier_6190_in_dense_6219, _frontier_6190, _frontier_alt_6200, _frontier_in_dense_6203, _visited_alt_6208, _visited_use_dense_6214, G, frontier, level, level_idx, visited, ) = kernel_86c2174bea824a70ba15b689c24db6df(_visited_alt_6208, frontier, __frontier_6190_alt_6216, __frontier_6190_in_dense_6219, _frontier_6190, _frontier_alt_6200, _frontier_in_dense_6203, G, level, level_idx, visited, _visited_use_dense_6214, finch_size(frontier, 0), finch_size(frontier, 1))
                else
                    _visited_in_dense_6211 = glam_release!(_visited_in_dense_6211, glam_args)
                    (__frontier_6190_alt_6216, __frontier_6190_in_dense_6219, _frontier_6190, _frontier_alt_6200, _frontier_in_dense_6203, _visited_alt_6208, G, frontier, level, level_idx, visited, ) = kernel_43bec8039b6942ddaaa3e49d993a8d3d(visited, frontier, __frontier_6190_alt_6216, __frontier_6190_in_dense_6219, _frontier_6190, _frontier_alt_6200, _frontier_in_dense_6203, _visited_alt_6208, G, level, level_idx, finch_size(frontier, 0), finch_size(frontier, 1))
                    _visited_stored_6215 = glam_dimension_size(visited, 1)
                    _visited_use_dense_6214 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_6190_alt_6216, __frontier_6190_in_dense_6219, _frontier_6190, _frontier_alt_6200, _frontier_in_dense_6203, _visited_alt_6208, _visited_use_dense_6214, G, frontier, level, level_idx, visited, ) = kernel_2fa3a16b2c3c40f0a698d31b1df9ad63(_visited_stored_6215, visited, __frontier_6190_alt_6216, __frontier_6190_in_dense_6219, _frontier_6190, _frontier_alt_6200, _frontier_in_dense_6203, _visited_alt_6208, G, frontier, level, level_idx, _visited_use_dense_6214)
                    _visited_stored_6215 = glam_release!(_visited_stored_6215, glam_args)
                    if _visited_use_dense_6214[]
                        _visited_alt_6208 = glam_release!(_visited_alt_6208, glam_args)
                        _visited_alt_6208 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(visited, 0), finch_size(visited, 1), ))
                        (__frontier_6190_alt_6216, __frontier_6190_in_dense_6219, _frontier_6190, _frontier_alt_6200, _frontier_in_dense_6203, _visited_alt_6208, _visited_use_dense_6214, G, frontier, level, level_idx, visited, ) = kernel_20453be15c764bf79551be298cb5b03b(visited, __frontier_6190_alt_6216, __frontier_6190_in_dense_6219, _frontier_6190, _frontier_alt_6200, _frontier_in_dense_6203, _visited_use_dense_6214, G, frontier, level, level_idx, _visited_alt_6208, finch_size(visited, 0), finch_size(visited, 1))
                    end
                end
                _visited_in_dense_6211 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_6190_alt_6216, __frontier_6190_in_dense_6219, _frontier_6190, _frontier_alt_6200, _frontier_in_dense_6203, _visited_alt_6208, _visited_in_dense_6211, _visited_use_dense_6214, G, frontier, level, level_idx, visited, ) = kernel_edd8294b77924f2eb26e300e7d3c780c(_visited_use_dense_6214, __frontier_6190_alt_6216, __frontier_6190_in_dense_6219, _frontier_6190, _frontier_alt_6200, _frontier_in_dense_6203, _visited_alt_6208, G, frontier, level, level_idx, visited, _visited_in_dense_6211)
                if _visited_use_dense_6214[]
                    _visited_use_dense_6214 = glam_release!(_visited_use_dense_6214, glam_args)
                    if __frontier_6190_in_dense_6219[]
                        __frontier_6190_in_dense_6219 = glam_release!(__frontier_6190_in_dense_6219, glam_args)
                        __frontier_6190_alt_6216 = glam_release!(__frontier_6190_alt_6216, glam_args)
                        __frontier_6190_alt_6216 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(frontier, 0), finch_size(G, 1), ))
                        __frontier_6190_nnz_6230 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        __frontier_6190_use_dense_6228 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_6190_to_sparse_6229 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__frontier_6190_alt_6216, __frontier_6190_to_sparse_6229, __frontier_6190_use_dense_6228, _frontier_6190, _frontier_alt_6200, _frontier_in_dense_6203, _visited_alt_6208, _visited_in_dense_6211, G, frontier, level, level_idx, visited, ) = kernel_e160a53a4f02430da939c6472d2fd7a7(frontier, G, _visited_alt_6208, _frontier_6190, _frontier_alt_6200, _frontier_in_dense_6203, _visited_in_dense_6211, level, level_idx, visited, __frontier_6190_alt_6216, __frontier_6190_nnz_6230, __frontier_6190_use_dense_6228, __frontier_6190_to_sparse_6229, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1), finch_size(__frontier_6190_alt_6216, 0), finch_size(__frontier_6190_alt_6216, 1))
                        __frontier_6190_nnz_6230 = glam_release!(__frontier_6190_nnz_6230, glam_args)
                        if __frontier_6190_to_sparse_6229[]
                            __frontier_6190_to_sparse_6229 = glam_release!(__frontier_6190_to_sparse_6229, glam_args)
                            _frontier_6190 = glam_release!(_frontier_6190, glam_args)
                            _frontier_6190 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__frontier_6190_alt_6216, 0), finch_size(__frontier_6190_alt_6216, 1), ))
                            (__frontier_6190_alt_6216, __frontier_6190_use_dense_6228, _frontier_6190, _frontier_alt_6200, _frontier_in_dense_6203, _visited_alt_6208, _visited_in_dense_6211, G, frontier, level, level_idx, visited, ) = kernel_7c6abf61d4ed4b499ad4c565c7fc25c5(__frontier_6190_alt_6216, __frontier_6190_use_dense_6228, _frontier_alt_6200, _frontier_in_dense_6203, _visited_alt_6208, _visited_in_dense_6211, G, frontier, level, level_idx, visited, _frontier_6190, finch_size(__frontier_6190_alt_6216, 0), finch_size(__frontier_6190_alt_6216, 1))
                        else
                            __frontier_6190_to_sparse_6229 = glam_release!(__frontier_6190_to_sparse_6229, glam_args)
                        end
                    else
                        __frontier_6190_in_dense_6219 = glam_release!(__frontier_6190_in_dense_6219, glam_args)
                        _frontier_6190 = glam_release!(_frontier_6190, glam_args)
                        _frontier_6190 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(frontier, 0), finch_size(G, 1), ))
                        (__frontier_6190_alt_6216, _frontier_6190, _frontier_alt_6200, _frontier_in_dense_6203, _visited_alt_6208, _visited_in_dense_6211, G, frontier, level, level_idx, visited, ) = kernel_509a5c947a674c7f8b36bf1d89b65d91(frontier, G, _visited_alt_6208, __frontier_6190_alt_6216, _frontier_alt_6200, _frontier_in_dense_6203, _visited_in_dense_6211, level, level_idx, visited, _frontier_6190, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                        __frontier_6190_stored_6231 = glam_dimension_size(_frontier_6190, 1)
                        __frontier_6190_use_dense_6228 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__frontier_6190_alt_6216, __frontier_6190_use_dense_6228, _frontier_6190, _frontier_alt_6200, _frontier_in_dense_6203, _visited_alt_6208, _visited_in_dense_6211, G, frontier, level, level_idx, visited, ) = kernel_a8a91eeacd9944388ed09468dca39f91(__frontier_6190_stored_6231, _frontier_6190, __frontier_6190_alt_6216, _frontier_alt_6200, _frontier_in_dense_6203, _visited_alt_6208, _visited_in_dense_6211, G, frontier, level, level_idx, visited, __frontier_6190_use_dense_6228)
                        __frontier_6190_stored_6231 = glam_release!(__frontier_6190_stored_6231, glam_args)
                        if __frontier_6190_use_dense_6228[]
                            __frontier_6190_alt_6216 = glam_release!(__frontier_6190_alt_6216, glam_args)
                            __frontier_6190_alt_6216 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_6190, 0), finch_size(_frontier_6190, 1), ))
                            (__frontier_6190_alt_6216, __frontier_6190_use_dense_6228, _frontier_6190, _frontier_alt_6200, _frontier_in_dense_6203, _visited_alt_6208, _visited_in_dense_6211, G, frontier, level, level_idx, visited, ) = kernel_53c7bd6fa24b45e3a222aac8a22c06e4(_frontier_6190, __frontier_6190_use_dense_6228, _frontier_alt_6200, _frontier_in_dense_6203, _visited_alt_6208, _visited_in_dense_6211, G, frontier, level, level_idx, visited, __frontier_6190_alt_6216, finch_size(_frontier_6190, 0), finch_size(_frontier_6190, 1))
                        end
                    end
                    __frontier_6190_in_dense_6219 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_6190_alt_6216, __frontier_6190_in_dense_6219, _frontier_6190, _frontier_alt_6200, _frontier_in_dense_6203, _visited_alt_6208, _visited_in_dense_6211, G, frontier, level, level_idx, visited, ) = kernel_77ca9d7b23e841dc9b809aa8a235a371(__frontier_6190_use_dense_6228, __frontier_6190_alt_6216, _frontier_6190, _frontier_alt_6200, _frontier_in_dense_6203, _visited_alt_6208, _visited_in_dense_6211, G, frontier, level, level_idx, visited, __frontier_6190_in_dense_6219)
                    __frontier_6190_use_dense_6228 = glam_release!(__frontier_6190_use_dense_6228, glam_args)
                else
                    _visited_use_dense_6214 = glam_release!(_visited_use_dense_6214, glam_args)
                    if __frontier_6190_in_dense_6219[]
                        __frontier_6190_in_dense_6219 = glam_release!(__frontier_6190_in_dense_6219, glam_args)
                        __frontier_6190_alt_6216 = glam_release!(__frontier_6190_alt_6216, glam_args)
                        __frontier_6190_alt_6216 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(frontier, 0), finch_size(G, 1), ))
                        __frontier_6190_nnz_6234 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        __frontier_6190_use_dense_6232 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_6190_to_sparse_6233 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__frontier_6190_alt_6216, __frontier_6190_to_sparse_6233, __frontier_6190_use_dense_6232, _frontier_6190, _frontier_alt_6200, _frontier_in_dense_6203, _visited_alt_6208, _visited_in_dense_6211, G, frontier, level, level_idx, visited, ) = kernel_8183eb89e8f64881aef39889c5d99f19(frontier, G, visited, _frontier_6190, _frontier_alt_6200, _frontier_in_dense_6203, _visited_alt_6208, _visited_in_dense_6211, level, level_idx, __frontier_6190_alt_6216, __frontier_6190_nnz_6234, __frontier_6190_use_dense_6232, __frontier_6190_to_sparse_6233, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1), finch_size(__frontier_6190_alt_6216, 0), finch_size(__frontier_6190_alt_6216, 1))
                        __frontier_6190_nnz_6234 = glam_release!(__frontier_6190_nnz_6234, glam_args)
                        if __frontier_6190_to_sparse_6233[]
                            __frontier_6190_to_sparse_6233 = glam_release!(__frontier_6190_to_sparse_6233, glam_args)
                            _frontier_6190 = glam_release!(_frontier_6190, glam_args)
                            _frontier_6190 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__frontier_6190_alt_6216, 0), finch_size(__frontier_6190_alt_6216, 1), ))
                            (__frontier_6190_alt_6216, __frontier_6190_use_dense_6232, _frontier_6190, _frontier_alt_6200, _frontier_in_dense_6203, _visited_alt_6208, _visited_in_dense_6211, G, frontier, level, level_idx, visited, ) = kernel_7c6abf61d4ed4b499ad4c565c7fc25c5(__frontier_6190_alt_6216, __frontier_6190_use_dense_6232, _frontier_alt_6200, _frontier_in_dense_6203, _visited_alt_6208, _visited_in_dense_6211, G, frontier, level, level_idx, visited, _frontier_6190, finch_size(__frontier_6190_alt_6216, 0), finch_size(__frontier_6190_alt_6216, 1))
                        else
                            __frontier_6190_to_sparse_6233 = glam_release!(__frontier_6190_to_sparse_6233, glam_args)
                        end
                    else
                        __frontier_6190_in_dense_6219 = glam_release!(__frontier_6190_in_dense_6219, glam_args)
                        _frontier_6190 = glam_release!(_frontier_6190, glam_args)
                        _frontier_6190 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(frontier, 0), finch_size(G, 1), ))
                        (__frontier_6190_alt_6216, _frontier_6190, _frontier_alt_6200, _frontier_in_dense_6203, _visited_alt_6208, _visited_in_dense_6211, G, frontier, level, level_idx, visited, ) = kernel_7c5382f7da0f4850b6fb92f73d04247c(frontier, G, visited, __frontier_6190_alt_6216, _frontier_alt_6200, _frontier_in_dense_6203, _visited_alt_6208, _visited_in_dense_6211, level, level_idx, _frontier_6190, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                        __frontier_6190_stored_6235 = glam_dimension_size(_frontier_6190, 1)
                        __frontier_6190_use_dense_6232 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__frontier_6190_alt_6216, __frontier_6190_use_dense_6232, _frontier_6190, _frontier_alt_6200, _frontier_in_dense_6203, _visited_alt_6208, _visited_in_dense_6211, G, frontier, level, level_idx, visited, ) = kernel_a8a91eeacd9944388ed09468dca39f91(__frontier_6190_stored_6235, _frontier_6190, __frontier_6190_alt_6216, _frontier_alt_6200, _frontier_in_dense_6203, _visited_alt_6208, _visited_in_dense_6211, G, frontier, level, level_idx, visited, __frontier_6190_use_dense_6232)
                        __frontier_6190_stored_6235 = glam_release!(__frontier_6190_stored_6235, glam_args)
                        if __frontier_6190_use_dense_6232[]
                            __frontier_6190_alt_6216 = glam_release!(__frontier_6190_alt_6216, glam_args)
                            __frontier_6190_alt_6216 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_6190, 0), finch_size(_frontier_6190, 1), ))
                            (__frontier_6190_alt_6216, __frontier_6190_use_dense_6232, _frontier_6190, _frontier_alt_6200, _frontier_in_dense_6203, _visited_alt_6208, _visited_in_dense_6211, G, frontier, level, level_idx, visited, ) = kernel_53c7bd6fa24b45e3a222aac8a22c06e4(_frontier_6190, __frontier_6190_use_dense_6232, _frontier_alt_6200, _frontier_in_dense_6203, _visited_alt_6208, _visited_in_dense_6211, G, frontier, level, level_idx, visited, __frontier_6190_alt_6216, finch_size(_frontier_6190, 0), finch_size(_frontier_6190, 1))
                        end
                    end
                    __frontier_6190_in_dense_6219 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_6190_alt_6216, __frontier_6190_in_dense_6219, _frontier_6190, _frontier_alt_6200, _frontier_in_dense_6203, _visited_alt_6208, _visited_in_dense_6211, G, frontier, level, level_idx, visited, ) = kernel_77ca9d7b23e841dc9b809aa8a235a371(__frontier_6190_use_dense_6232, __frontier_6190_alt_6216, _frontier_6190, _frontier_alt_6200, _frontier_in_dense_6203, _visited_alt_6208, _visited_in_dense_6211, G, frontier, level, level_idx, visited, __frontier_6190_in_dense_6219)
                    __frontier_6190_use_dense_6232 = glam_release!(__frontier_6190_use_dense_6232, glam_args)
                end
            end
            if __frontier_6190_in_dense_6219[]
                if _frontier_in_dense_6203[]
                    _frontier_in_dense_6203 = glam_release!(_frontier_in_dense_6203, glam_args)
                    _frontier_alt_6200 = glam_release!(_frontier_alt_6200, glam_args)
                    _frontier_alt_6200 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_6190_alt_6216, 0), finch_size(__frontier_6190_alt_6216, 1), ))
                    _frontier_nnz_6206 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _frontier_use_dense_6204 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _frontier_to_sparse_6205 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_6190_alt_6216, __frontier_6190_in_dense_6219, _frontier_6190, _frontier_alt_6200, _frontier_to_sparse_6205, _frontier_use_dense_6204, _visited_alt_6208, _visited_in_dense_6211, G, frontier, level, level_idx, visited, ) = kernel_57a8abb07b714456b5b2c3c072655ef5(__frontier_6190_alt_6216, __frontier_6190_in_dense_6219, _frontier_6190, _visited_alt_6208, _visited_in_dense_6211, G, frontier, level, level_idx, visited, _frontier_alt_6200, _frontier_nnz_6206, _frontier_use_dense_6204, _frontier_to_sparse_6205, finch_size(__frontier_6190_alt_6216, 0), finch_size(__frontier_6190_alt_6216, 1))
                    _frontier_nnz_6206 = glam_release!(_frontier_nnz_6206, glam_args)
                    if _frontier_to_sparse_6205[]
                        _frontier_to_sparse_6205 = glam_release!(_frontier_to_sparse_6205, glam_args)
                        frontier = glam_release!(frontier, glam_args)
                        frontier = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__frontier_6190_alt_6216, 0), finch_size(__frontier_6190_alt_6216, 1), ))
                        (__frontier_6190_alt_6216, __frontier_6190_in_dense_6219, _frontier_6190, _frontier_alt_6200, _frontier_use_dense_6204, _visited_alt_6208, _visited_in_dense_6211, G, frontier, level, level_idx, visited, ) = kernel_94614a668086411e81e5b1459570391b(__frontier_6190_alt_6216, __frontier_6190_in_dense_6219, _frontier_6190, _frontier_alt_6200, _frontier_use_dense_6204, _visited_alt_6208, _visited_in_dense_6211, G, level, level_idx, visited, frontier, finch_size(__frontier_6190_alt_6216, 0), finch_size(__frontier_6190_alt_6216, 1))
                    else
                        _frontier_to_sparse_6205 = glam_release!(_frontier_to_sparse_6205, glam_args)
                    end
                else
                    _frontier_in_dense_6203 = glam_release!(_frontier_in_dense_6203, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__frontier_6190_alt_6216, 0), finch_size(__frontier_6190_alt_6216, 1), ))
                    (__frontier_6190_alt_6216, __frontier_6190_in_dense_6219, _frontier_6190, _frontier_alt_6200, _visited_alt_6208, _visited_in_dense_6211, G, frontier, level, level_idx, visited, ) = kernel_3c7401217b954c0b97ee3aef633c44cc(__frontier_6190_alt_6216, __frontier_6190_in_dense_6219, _frontier_6190, _frontier_alt_6200, _visited_alt_6208, _visited_in_dense_6211, G, level, level_idx, visited, frontier, finch_size(__frontier_6190_alt_6216, 0), finch_size(__frontier_6190_alt_6216, 1))
                    _frontier_stored_6207 = glam_dimension_size(frontier, 1)
                    _frontier_use_dense_6204 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_6190_alt_6216, __frontier_6190_in_dense_6219, _frontier_6190, _frontier_alt_6200, _frontier_use_dense_6204, _visited_alt_6208, _visited_in_dense_6211, G, frontier, level, level_idx, visited, ) = kernel_173c7af2886c43c58b2852175911c764(_frontier_stored_6207, frontier, __frontier_6190_alt_6216, __frontier_6190_in_dense_6219, _frontier_6190, _frontier_alt_6200, _visited_alt_6208, _visited_in_dense_6211, G, level, level_idx, visited, _frontier_use_dense_6204)
                    _frontier_stored_6207 = glam_release!(_frontier_stored_6207, glam_args)
                    if _frontier_use_dense_6204[]
                        _frontier_alt_6200 = glam_release!(_frontier_alt_6200, glam_args)
                        _frontier_alt_6200 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(frontier, 0), finch_size(frontier, 1), ))
                        (__frontier_6190_alt_6216, __frontier_6190_in_dense_6219, _frontier_6190, _frontier_alt_6200, _frontier_use_dense_6204, _visited_alt_6208, _visited_in_dense_6211, G, frontier, level, level_idx, visited, ) = kernel_3c2e4b3d73024600bfce5e5ad605ee96(frontier, __frontier_6190_alt_6216, __frontier_6190_in_dense_6219, _frontier_6190, _frontier_use_dense_6204, _visited_alt_6208, _visited_in_dense_6211, G, level, level_idx, visited, _frontier_alt_6200, finch_size(frontier, 0), finch_size(frontier, 1))
                    end
                end
            else
                if _frontier_in_dense_6203[]
                    _frontier_in_dense_6203 = glam_release!(_frontier_in_dense_6203, glam_args)
                    _frontier_alt_6200 = glam_release!(_frontier_alt_6200, glam_args)
                    _frontier_alt_6200 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_6190, 0), finch_size(_frontier_6190, 1), ))
                    _frontier_nnz_6206 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _frontier_use_dense_6204 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _frontier_to_sparse_6205 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_6190_alt_6216, __frontier_6190_in_dense_6219, _frontier_6190, _frontier_alt_6200, _frontier_to_sparse_6205, _frontier_use_dense_6204, _visited_alt_6208, _visited_in_dense_6211, G, frontier, level, level_idx, visited, ) = kernel_c12ad388aed9406ead3934099b516c07(_frontier_6190, __frontier_6190_alt_6216, __frontier_6190_in_dense_6219, _visited_alt_6208, _visited_in_dense_6211, G, frontier, level, level_idx, visited, _frontier_alt_6200, _frontier_nnz_6206, _frontier_use_dense_6204, _frontier_to_sparse_6205, finch_size(_frontier_6190, 0), finch_size(_frontier_6190, 1), finch_size(_frontier_alt_6200, 0), finch_size(_frontier_alt_6200, 1))
                    _frontier_nnz_6206 = glam_release!(_frontier_nnz_6206, glam_args)
                    if _frontier_to_sparse_6205[]
                        _frontier_to_sparse_6205 = glam_release!(_frontier_to_sparse_6205, glam_args)
                        frontier = glam_release!(frontier, glam_args)
                        frontier = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_frontier_alt_6200, 0), finch_size(_frontier_alt_6200, 1), ))
                        (__frontier_6190_alt_6216, __frontier_6190_in_dense_6219, _frontier_6190, _frontier_alt_6200, _frontier_use_dense_6204, _visited_alt_6208, _visited_in_dense_6211, G, frontier, level, level_idx, visited, ) = kernel_8e101b06419e4fe4b684aad6237a76b0(_frontier_alt_6200, __frontier_6190_alt_6216, __frontier_6190_in_dense_6219, _frontier_6190, _frontier_use_dense_6204, _visited_alt_6208, _visited_in_dense_6211, G, level, level_idx, visited, frontier, finch_size(_frontier_alt_6200, 0), finch_size(_frontier_alt_6200, 1))
                    else
                        _frontier_to_sparse_6205 = glam_release!(_frontier_to_sparse_6205, glam_args)
                    end
                else
                    _frontier_in_dense_6203 = glam_release!(_frontier_in_dense_6203, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_frontier_6190, 0), finch_size(_frontier_6190, 1), ))
                    (__frontier_6190_alt_6216, __frontier_6190_in_dense_6219, _frontier_6190, _frontier_alt_6200, _visited_alt_6208, _visited_in_dense_6211, G, frontier, level, level_idx, visited, ) = kernel_08faec586195419ea396b15b1853bf00(_frontier_6190, __frontier_6190_alt_6216, __frontier_6190_in_dense_6219, _frontier_alt_6200, _visited_alt_6208, _visited_in_dense_6211, G, level, level_idx, visited, frontier, finch_size(_frontier_6190, 0), finch_size(_frontier_6190, 1))
                    _frontier_stored_6207 = glam_dimension_size(frontier, 1)
                    _frontier_use_dense_6204 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_6190_alt_6216, __frontier_6190_in_dense_6219, _frontier_6190, _frontier_alt_6200, _frontier_use_dense_6204, _visited_alt_6208, _visited_in_dense_6211, G, frontier, level, level_idx, visited, ) = kernel_173c7af2886c43c58b2852175911c764(_frontier_stored_6207, frontier, __frontier_6190_alt_6216, __frontier_6190_in_dense_6219, _frontier_6190, _frontier_alt_6200, _visited_alt_6208, _visited_in_dense_6211, G, level, level_idx, visited, _frontier_use_dense_6204)
                    _frontier_stored_6207 = glam_release!(_frontier_stored_6207, glam_args)
                    if _frontier_use_dense_6204[]
                        _frontier_alt_6200 = glam_release!(_frontier_alt_6200, glam_args)
                        _frontier_alt_6200 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_6190, 0), finch_size(_frontier_6190, 1), ))
                        (__frontier_6190_alt_6216, __frontier_6190_in_dense_6219, _frontier_6190, _frontier_alt_6200, _frontier_use_dense_6204, _visited_alt_6208, _visited_in_dense_6211, G, frontier, level, level_idx, visited, ) = kernel_017bff0915eb44799f0a32bdafa2c13a(_frontier_6190, __frontier_6190_alt_6216, __frontier_6190_in_dense_6219, _frontier_use_dense_6204, _visited_alt_6208, _visited_in_dense_6211, G, frontier, level, level_idx, visited, _frontier_alt_6200, finch_size(_frontier_6190, 0), finch_size(_frontier_6190, 1))
                    end
                end
            end
            _frontier_in_dense_6203 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__frontier_6190_alt_6216, __frontier_6190_in_dense_6219, _frontier_6190, _frontier_alt_6200, _frontier_in_dense_6203, _frontier_use_dense_6204, _visited_alt_6208, _visited_in_dense_6211, G, frontier, level, level_idx, visited, ) = kernel_c84c5c056445468b8a212402debf4896(_frontier_use_dense_6204, level_idx, __frontier_6190_alt_6216, __frontier_6190_in_dense_6219, _frontier_6190, _frontier_alt_6200, _visited_alt_6208, _visited_in_dense_6211, G, frontier, level, visited, _frontier_in_dense_6203)
            if _frontier_use_dense_6204[]
                _frontier_use_dense_6204 = glam_release!(_frontier_use_dense_6204, glam_args)
                nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_6190_alt_6216, __frontier_6190_in_dense_6219, _frontier_6190, _frontier_alt_6200, _frontier_in_dense_6203, _visited_alt_6208, _visited_in_dense_6211, G, frontier, level, level_idx, nonempty, visited, ) = kernel_dbea2f3cad244c06b67a2fd5e16c1d02(_frontier_alt_6200, __frontier_6190_alt_6216, __frontier_6190_in_dense_6219, _frontier_6190, _frontier_in_dense_6203, _visited_alt_6208, _visited_in_dense_6211, G, frontier, level, level_idx, visited, nonempty, finch_size(_frontier_alt_6200, 0), finch_size(_frontier_alt_6200, 1))
            else
                _frontier_use_dense_6204 = glam_release!(_frontier_use_dense_6204, glam_args)
                nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_6190_alt_6216, __frontier_6190_in_dense_6219, _frontier_6190, _frontier_alt_6200, _frontier_in_dense_6203, _visited_alt_6208, _visited_in_dense_6211, G, frontier, level, level_idx, nonempty, visited, ) = kernel_251abbe352604c62adae63b2275d8a1a(frontier, __frontier_6190_alt_6216, __frontier_6190_in_dense_6219, _frontier_6190, _frontier_alt_6200, _frontier_in_dense_6203, _visited_alt_6208, _visited_in_dense_6211, G, level, level_idx, visited, nonempty, finch_size(frontier, 0), finch_size(frontier, 1))
            end
        end
        nonempty = glam_release!(nonempty, glam_args)
        break
    end
    nonempty = glam_release!(nonempty, glam_args)
    __frontier_6190_alt_6216 = glam_release!(__frontier_6190_alt_6216, glam_args)
    _frontier_6190 = glam_release!(_frontier_6190, glam_args)
    _frontier_alt_6200 = glam_release!(_frontier_alt_6200, glam_args)
    _visited_alt_6208 = glam_release!(_visited_alt_6208, glam_args)
    frontier = glam_release!(frontier, glam_args)
    level_idx = glam_release!(level_idx, glam_args)
    visited = glam_release!(visited, glam_args)
    if _frontier_in_dense_6203[]
        _frontier_in_dense_6203 = glam_release!(_frontier_in_dense_6203, glam_args)
    else
        _frontier_in_dense_6203 = glam_release!(_frontier_in_dense_6203, glam_args)
    end
    if _visited_in_dense_6211[]
        _visited_in_dense_6211 = glam_release!(_visited_in_dense_6211, glam_args)
    else
        _visited_in_dense_6211 = glam_release!(_visited_in_dense_6211, glam_args)
    end
    if __frontier_6190_in_dense_6219[]
        __frontier_6190_in_dense_6219 = glam_release!(__frontier_6190_in_dense_6219, glam_args)
    else
        __frontier_6190_in_dense_6219 = glam_release!(__frontier_6190_in_dense_6219, glam_args)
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
