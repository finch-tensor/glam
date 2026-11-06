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

# block kernel 0
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #init_arg#37432 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#37432, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_125833d6e84042b39259c4d6c770e309(v0,v1)
        v1[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v1,v0
    end
end)

# block kernel 1
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), k :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#37434 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#37434, G, decomp, degree, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_05c3d9f294274d4eb10bcb0a99d3c42d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v10,v11)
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
        v5[] <<Finch.initwrite(0)>>= 0
        v6 .= false
        v6[] <<Finch.initwrite(false)>>= (v4[] > 0)
        return v6,v0,v1,v2,v5,v3,v4
    end
end)

# block kernel 2
# arguments: k :: FiberTensorFType(ElementLevelFType(fv=0)), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#37435 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#37437 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #condition#37435, #init_arg#37437, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_d5832bb6c5204e4aa2944d5137200cb7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v15)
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
        v9[] <<Finch.initwrite(0)>>= finch_size(v2,0)
        return v8,v9,v4,v3,v1,v6,v7,v0,v2,v5
    end
end)

# block kernel 3
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #condition#37435 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#37436 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0)), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_in_dense#37438 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#37445 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #condition#37435, #init_arg#37445, #remaining_alt#37436, #remaining_in_dense#37438, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_d89350286c574ffaae20c208aac69f6c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v10[] <<Finch.initwrite(false)>>= true
        v11[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v1,v11,v2,v10,v3,v4,v5,v0,v6,v7,v8,v9
    end
end)

# block kernel 4
# arguments: #condition#37435 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#37444 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#37436 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#37438 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0)), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_in_dense#37446 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#37435, #frontier_alt#37444, #frontier_in_dense#37446, #remaining_alt#37436, #remaining_in_dense#37438, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_0d43db3db612458384017950fe9fc370(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12[] <<Finch.initwrite(false)>>= false
        return v0,v1,v12,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 5
# arguments: remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_alt#37444 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#37446 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#37436 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#37438 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #remaining_count#37426 :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #degree#37427 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #condition#37435 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#37435, #frontier_alt#37444, #frontier_in_dense#37446, #remaining_alt#37436, #remaining_in_dense#37438, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = 1
        v17 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_30cca31e93e44c4f94aa98abe247a161(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v19)
        v12[] <<Finch.initwrite(0)>>= (v0[] - v1[])
        for v26 = 1:v17
            v2[v26] &= !(v3[v26])
        end
        v13 .= 0
        for v27 = 1:v17
            if !isequal(v3[v27],false)
                for v28 = 1:v19
                    v13[v28] += Finch.and(Finch.and(v3[v27],v4[v28,v27]),v2[v28])
                end
            end
        end
        v14 .= 0
        for v29 = 1:v16
            v14[v29] <<Finch.initwrite(0)>>= ifelse(v2[v29],(v5[v29] - v13[v29]),0)
        end
        v3 .= false
        for v30 = 1:v16
            if !isequal(Finch.and(v2[v30],(v14[v30] <= v6[])),false)
                v3[v30] <<Finch.initwrite(false)>>= Finch.and(v2[v30],(v14[v30] <= v6[]))
            end
        end
        v1 .= 0
        for v31 = 1:v17
            v1[] += v3[v31]
        end
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= (v1[] > 0)
        return v15,v7,v8,v9,v10,v4,v11,v14,v3,v1,v6,v2,v12
    end
end)

# block kernel 6
# arguments: remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_alt#37444 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#37446 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#37436 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#37438 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_count#37426 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #frontier_alt#37444, #frontier_in_dense#37446, #remaining_alt#37436, #remaining_in_dense#37438, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_3949dd9180134e8fbef6d7248e7a8e25(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12[] <<Finch.initwrite(0)>>= (v0[] - v1[])
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 7
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#37444 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#37446 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#37436 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_nnz#37441 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_use_dense#37439 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_to_sparse#37440 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier_alt#37444, #frontier_in_dense#37446, #remaining_alt#37436, #remaining_to_sparse#37440, #remaining_use_dense#37439, G, decomp, degree, frontier, k, remaining, remaining_count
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
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_9da602c9a8d344d7a3cabb3177bcef5c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        for v21 = 1:v14
            v0[v21] &= !(v1[v21])
        end
        v10 .= 0
        for v22 = 1:v13
            v10[] += !isequal(v0[v22],false)
        end
        v11[] <<Finch.initwrite(false)>>= (v10[] > (0.1 * finch_size(v0,0)))
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= !(v11[])
        return v1,v2,v3,v12,v11,v4,v5,v6,v7,v8,v0,v9
    end
end)

# block kernel 8
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#37444 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#37446 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_use_dense#37439 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_alt#37436 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: #frontier_alt#37444, #frontier_in_dense#37446, #remaining_alt#37436, #remaining_use_dense#37439, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = 1
    Finch.@finch_kernel function kernel_47f469f14c654969a14d2d44ef1fe721(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v10 .= false
        for v19 = 1:v11
            if !isequal(v0[v19],false)
                v10[v19] <<Finch.initwrite(false)>>= v0[v19]
            end
        end
        return v1,v2,v10,v3,v4,v5,v6,v7,v8,v0,v9
    end
end)

# block kernel 9
# arguments: #remaining_alt#37436 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#37444 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#37446 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #frontier_alt#37444, #frontier_in_dense#37446, #remaining_alt#37436, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_80c783e8d06c4704be4670387b125454(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v11)
        for v18 = 1:v11
            v0[v18] &= !(v1[v18])
        end
        return v1,v2,v0,v3,v4,v5,v6,v7,v8,v9
    end
end)

# block kernel 10
# arguments: #remaining_stored#37442 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #remaining_alt#37436 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#37444 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#37446 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_use_dense#37439 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier_alt#37444, #frontier_in_dense#37446, #remaining_alt#37436, #remaining_use_dense#37439, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_0be316d93cc8487a9448a69811868ee6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v11[] <<Finch.initwrite(false)>>= (v0[] > (0.1 * finch_size(v1,0)))
        return v2,v3,v1,v11,v4,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 11
# arguments: #remaining_alt#37436 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#37444 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#37446 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_use_dense#37439 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: #frontier_alt#37444, #frontier_in_dense#37446, #remaining_alt#37436, #remaining_use_dense#37439, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_1a760d17360f4e3392fa894c749575bc(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v10 .= false
        for v19 = 1:v11
            v10[v19] <<Finch.initwrite(false)>>= v0[v19]
        end
        return v1,v2,v0,v3,v4,v5,v6,v7,v8,v10,v9
    end
end)

# block kernel 12
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#37444 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#37446 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#37436 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_nnz#37441 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_use_dense#37439 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_to_sparse#37440 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier_alt#37444, #frontier_in_dense#37446, #remaining_alt#37436, #remaining_to_sparse#37440, #remaining_use_dense#37439, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_2f58f1ee7a83440980b6d5d54896bad5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        for v21 = 1:v14
            v0[v21] &= !(v1[v21])
        end
        v10 .= 0
        for v22 = 1:v13
            v10[] += !isequal(v0[v22],false)
        end
        v11[] <<Finch.initwrite(false)>>= (v10[] > (0.1 * finch_size(v0,0)))
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= !(v11[])
        return v2,v3,v4,v12,v11,v5,v6,v7,v1,v8,v0,v9
    end
end)

# block kernel 13
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#37444 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#37446 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_use_dense#37439 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_alt#37436 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: #frontier_alt#37444, #frontier_in_dense#37446, #remaining_alt#37436, #remaining_use_dense#37439, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_47f469f14c654969a14d2d44ef1fe721

# block kernel 14
# arguments: #remaining_alt#37436 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#37444 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#37446 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #frontier_alt#37444, #frontier_in_dense#37446, #remaining_alt#37436, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_8fec105cb8ff4d9dabd2666784379969(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v11)
        for v18 = 1:v11
            v0[v18] &= !(v1[v18])
        end
        return v2,v3,v0,v4,v5,v6,v1,v7,v8,v9
    end
end)

# block kernel 15
# arguments: #remaining_stored#37442 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #remaining_alt#37436 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#37444 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#37446 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_use_dense#37439 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier_alt#37444, #frontier_in_dense#37446, #remaining_alt#37436, #remaining_use_dense#37439, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_0be316d93cc8487a9448a69811868ee6

# block kernel 16
# arguments: #remaining_alt#37436 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#37444 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#37446 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_use_dense#37439 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: #frontier_alt#37444, #frontier_in_dense#37446, #remaining_alt#37436, #remaining_use_dense#37439, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_1a760d17360f4e3392fa894c749575bc

# block kernel 17
# arguments: #remaining_use_dense#37439 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#37444 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#37446 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#37436 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_in_dense#37438 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier_alt#37444, #frontier_in_dense#37446, #remaining_alt#37436, #remaining_in_dense#37438, #remaining_use_dense#37439, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_6ddc3d63fb51406db99dc9b22d5a285c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v11,v0,v4,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 18
# arguments: #frontier_alt#37444 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#37446 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#37436 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#37438 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: #frontier_alt#37444, #frontier_in_dense#37446, #remaining_alt#37436, #remaining_in_dense#37438, G, decomp, degree, delta, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v12 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_e8aa20d75bda4ab4a58c2dac99346ab9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14)
        v11 .= 0
        for v21 = 1:v12
            if !isequal(v0[v21],false)
                for v22 = 1:v14
                    v11[v22] += Finch.and(Finch.and(v0[v21],v1[v22,v21]),v2[v22])
                end
            end
        end
        return v0,v3,v4,v5,v1,v6,v7,v11,v8,v9,v2,v10
    end
end)

# block kernel 19
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#37444 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#37446 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#37436 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#37438 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: #frontier_alt#37444, #frontier_in_dense#37446, #remaining_alt#37436, #remaining_in_dense#37438, G, decomp, degree, delta, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v12 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_fa9633ae294241b2a71b7e91a922e1c4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14)
        v11 .= 0
        for v21 = 1:v12
            if !isequal(v0[v21],false)
                for v22 = 1:v14
                    v11[v22] += Finch.and(Finch.and(v0[v21],v1[v22,v21]),v2[v22])
                end
            end
        end
        return v3,v4,v5,v6,v1,v7,v8,v11,v0,v9,v2,v10
    end
end)

# block kernel 20
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #frontier_alt#37444 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#37446 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#37436 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#37438 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #degree#37427 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: #degree#37427, #frontier_alt#37444, #frontier_in_dense#37446, #remaining_alt#37436, #remaining_in_dense#37438, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v13 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_828ba2a3e9c644e89be2c1468f026f59(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v22)
        v12 .= 0
        for v23 = 1:v13
            v12[v23] <<Finch.initwrite(0)>>= ifelse(v0[v23],(v1[v23] - v2[v23]),0)
        end
        v1 .= 0
        for v24 = 1:v22
            v1[v24] <<Finch.initwrite(0)>>= v12[v24]
        end
        return v12,v3,v4,v5,v6,v7,v8,v1,v9,v10,v0,v11
    end
end)

# block kernel 21
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #degree#37427 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_alt#37436 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#37438 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_alt#37444 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_nnz#37449 :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_use_dense#37447 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#37448 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier_alt#37444, #frontier_to_sparse#37448, #frontier_use_dense#37447, #remaining_alt#37436, #remaining_in_dense#37438, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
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
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_21c6fbbf590d4546b34412ccbfa8996a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v22)
        v10 .= false
        for v23 = 1:v14
            v10[v23] <<Finch.initwrite(false)>>= Finch.and(v0[v23],(v1[v23] <= v2[]))
        end
        v11 .= 0
        for v24 = 1:v22
            v11[] += !isequal(v10[v24],false)
        end
        v12[] <<Finch.initwrite(false)>>= (v11[] > (0.1 * finch_size(v10,0)))
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= !(v12[])
        return v10,v13,v12,v3,v4,v5,v6,v7,v8,v2,v0,v9
    end
end)

# block kernel 22
# arguments: #frontier_alt#37444 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#37447 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#37436 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#37438 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: #frontier_alt#37444, #frontier_use_dense#37447, #remaining_alt#37436, #remaining_in_dense#37438, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = 1
    Finch.@finch_kernel function kernel_2e4d0d5272df4069a00ca539c86a8380(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v10 .= false
        for v19 = 1:v11
            if !isequal(v0[v19],false)
                v10[v19] <<Finch.initwrite(false)>>= v0[v19]
            end
        end
        return v0,v1,v2,v3,v4,v5,v6,v10,v7,v8,v9
    end
end)

# block kernel 23
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #degree#37427 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_alt#37444 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#37436 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#37438 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: #frontier_alt#37444, #remaining_alt#37436, #remaining_in_dense#37438, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = 1
    Finch.@finch_kernel function kernel_1d0510289dfb43e3ac60b8ffa65d1e0d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v10 .= false
        for v20 = 1:v11
            if !isequal(Finch.and(v0[v20],(v1[v20] <= v2[])),false)
                v10[v20] <<Finch.initwrite(false)>>= Finch.and(v0[v20],(v1[v20] <= v2[]))
            end
        end
        return v3,v4,v5,v6,v7,v8,v10,v2,v0,v9
    end
end)

# block kernel 24
# arguments: #frontier_stored#37450 :: FiberTensorFType(ElementLevelFType(fv=0.0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#37444 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#37436 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#37438 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_use_dense#37447 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier_alt#37444, #frontier_use_dense#37447, #remaining_alt#37436, #remaining_in_dense#37438, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_8c38087cc29941e3b65d1c8dea7f094a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v11[] <<Finch.initwrite(false)>>= (v0[] > (0.1 * finch_size(v1,0)))
        return v2,v11,v3,v4,v5,v6,v7,v1,v8,v9,v10
    end
end)

# block kernel 25
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#37447 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#37436 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#37438 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_alt#37444 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: #frontier_alt#37444, #frontier_use_dense#37447, #remaining_alt#37436, #remaining_in_dense#37438, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_7bb52c3f16fb482d91514122a5bb1d93(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v10 .= false
        for v19 = 1:v11
            v10[v19] <<Finch.initwrite(false)>>= v0[v19]
        end
        return v10,v1,v2,v3,v4,v5,v6,v0,v7,v8,v9
    end
end)

# block kernel 26
# arguments: #frontier_use_dense#37447 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#37444 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#37436 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#37438 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_in_dense#37446 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier_alt#37444, #frontier_in_dense#37446, #remaining_alt#37436, #remaining_in_dense#37438, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_1d92c5c6dcf5422ebcd0d10979e7b5d6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= v0[]
        return v1,v11,v2,v3,v4,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 27
# arguments: #frontier_alt#37444 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #remaining_alt#37436 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#37446 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_in_dense#37438 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: #frontier_alt#37444, #frontier_in_dense#37446, #remaining_alt#37436, #remaining_in_dense#37438, G, decomp, degree, delta, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v12 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_5538dc9b7d6541b5b9be61797f84a3d6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14)
        v11 .= 0
        for v21 = 1:v12
            if !isequal(v0[v21],false)
                for v22 = 1:v14
                    v11[v22] += Finch.and(Finch.and(v0[v21],v1[v22,v21]),v2[Finch.follow(v22)])
                end
            end
        end
        return v0,v3,v2,v4,v1,v5,v6,v11,v7,v8,v9,v10
    end
end)

# block kernel 28
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #remaining_alt#37436 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#37444 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#37446 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_in_dense#37438 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: #frontier_alt#37444, #frontier_in_dense#37446, #remaining_alt#37436, #remaining_in_dense#37438, G, decomp, degree, delta, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v12 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_de15ce48e964442380972b0fcebe19dd(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14)
        v11 .= 0
        for v21 = 1:v12
            if !isequal(v0[v21],false)
                for v22 = 1:v14
                    v11[v22] += Finch.and(Finch.and(v0[v21],v1[v22,v21]),v2[Finch.follow(v22)])
                end
            end
        end
        return v3,v4,v2,v5,v1,v6,v7,v11,v0,v8,v9,v10
    end
end)

# block kernel 29
# arguments: #remaining_alt#37436 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #frontier_alt#37444 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#37446 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_in_dense#37438 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #degree#37427 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: #degree#37427, #frontier_alt#37444, #frontier_in_dense#37446, #remaining_alt#37436, #remaining_in_dense#37438, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v13 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_cc58003e89f34795a3714d19b9fba4dc(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v22)
        v12 .= 0
        for v23 = 1:v13
            v12[v23] <<Finch.initwrite(0)>>= ifelse(v0[v23],(v1[v23] - v2[v23]),0)
        end
        v1 .= 0
        for v24 = 1:v22
            v1[v24] <<Finch.initwrite(0)>>= v12[v24]
        end
        return v12,v3,v4,v0,v5,v6,v7,v1,v8,v9,v10,v11
    end
end)

# block kernel 30
# arguments: #remaining_alt#37436 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #degree#37427 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_in_dense#37438 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_alt#37444 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_nnz#37453 :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_use_dense#37451 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#37452 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier_alt#37444, #frontier_to_sparse#37452, #frontier_use_dense#37451, #remaining_alt#37436, #remaining_in_dense#37438, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_7bf56dbe2ac54549985478268ac6b3d2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v22)
        v10 .= false
        for v23 = 1:v14
            v10[v23] <<Finch.initwrite(false)>>= Finch.and(v0[v23],(v1[v23] <= v2[]))
        end
        v11 .= 0
        for v24 = 1:v22
            v11[] += !isequal(v10[v24],false)
        end
        v12[] <<Finch.initwrite(false)>>= (v11[] > (0.1 * finch_size(v10,0)))
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= !(v12[])
        return v10,v13,v12,v0,v3,v4,v5,v6,v7,v2,v8,v9
    end
end)

# block kernel 31
# arguments: #frontier_alt#37444 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#37451 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#37436 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#37438 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: #frontier_alt#37444, #frontier_use_dense#37451, #remaining_alt#37436, #remaining_in_dense#37438, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_2e4d0d5272df4069a00ca539c86a8380

# block kernel 32
# arguments: #remaining_alt#37436 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #degree#37427 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_alt#37444 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#37438 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: #frontier_alt#37444, #remaining_alt#37436, #remaining_in_dense#37438, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = 1
    Finch.@finch_kernel function kernel_e402e6ea89d242869e05f3f6cfec75d0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v10 .= false
        for v20 = 1:v11
            if !isequal(Finch.and(v0[v20],(v1[v20] <= v2[])),false)
                v10[v20] <<Finch.initwrite(false)>>= Finch.and(v0[v20],(v1[v20] <= v2[]))
            end
        end
        return v3,v0,v4,v5,v6,v7,v10,v2,v8,v9
    end
end)

# block kernel 33
# arguments: #frontier_stored#37454 :: FiberTensorFType(ElementLevelFType(fv=0.0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#37444 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#37436 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#37438 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_use_dense#37451 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier_alt#37444, #frontier_use_dense#37451, #remaining_alt#37436, #remaining_in_dense#37438, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_8c38087cc29941e3b65d1c8dea7f094a

# block kernel 34
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#37451 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#37436 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#37438 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_alt#37444 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: #frontier_alt#37444, #frontier_use_dense#37451, #remaining_alt#37436, #remaining_in_dense#37438, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_7bb52c3f16fb482d91514122a5bb1d93

# block kernel 35
# arguments: #frontier_use_dense#37451 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#37444 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#37436 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#37438 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_in_dense#37446 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier_alt#37444, #frontier_in_dense#37446, #remaining_alt#37436, #remaining_in_dense#37438, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_1d92c5c6dcf5422ebcd0d10979e7b5d6

# block kernel 36
# arguments: #frontier_alt#37444 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#37446 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#37436 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#37438 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #frontier_alt#37444, #frontier_in_dense#37446, #remaining_alt#37436, #remaining_in_dense#37438, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_341055db4d014cacb17871c20906dffe(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11 .= 0
        for v20 = 1:v12
            v11[] += v0[v20]
        end
        return v0,v1,v2,v3,v4,v5,v6,v7,v11,v8,v9,v10
    end
end)

# block kernel 37
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#37444 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#37446 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#37436 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#37438 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #frontier_alt#37444, #frontier_in_dense#37446, #remaining_alt#37436, #remaining_in_dense#37438, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_9234aabd02874638a3935333a87e51b1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11 .= 0
        for v20 = 1:v12
            v11[] += v0[v20]
        end
        return v1,v2,v3,v4,v5,v6,v7,v0,v11,v8,v9,v10
    end
end)

# block kernel 38
# arguments: frontier_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_alt#37444 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#37446 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#37436 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#37438 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#37435 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#37435, #frontier_alt#37444, #frontier_in_dense#37446, #remaining_alt#37436, #remaining_in_dense#37438, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_1557cd853aaf4803a9b43aa6431d3cbd(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= (v0[] > 0)
        return v12,v1,v2,v3,v4,v5,v6,v7,v8,v0,v9,v10,v11
    end
end)

# block kernel 39
# arguments: #remaining_in_dense#37438 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_in_dense#37446 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#37436 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_in_alt#37443 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier_in_dense#37446, #remaining_alt#37436, #remaining_in_alt#37443, G, decomp, degree, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_8b10da50d048450cb0911eab3c28e21f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v9 .= false
        v9[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v2,v9,v3,v4,v5,v6,v7,v8
    end
end)

# block kernel 40
# arguments: #remaining_alt#37436 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#37446 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: #frontier_in_dense#37446, G, decomp, degree, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_8fb50f48b075482e93e28663d4714246(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v7 .= false
        for v14 = 1:v8
            v7[v14] <<Finch.initwrite(false)>>= v0[v14]
        end
        return v1,v2,v3,v4,v5,v7,v6
    end
end)

# block kernel 41
# arguments: remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #condition#37434 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#37434, G, decomp, degree, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_a1de7a245849463ab29a0a5103213a9f(v0,v1,v2,v3,v4,v5,v6)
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

function kcore_all(G)
    local _init_arg_37432, decomp, degree, remaining, remaining_count, k, _condition_37434, frontier, frontier_count, _condition_37435, _init_arg_37437, _remaining_alt_37436, _remaining_in_dense_37438, _init_arg_37445, _frontier_alt_37444, _frontier_in_dense_37446, _remaining_count_37426, delta, _degree_37427, _remaining_nnz_37441, _remaining_use_dense_37439, _remaining_to_sparse_37440, _remaining_stored_37442, _frontier_nnz_37449, _frontier_use_dense_37447, _frontier_to_sparse_37448, _frontier_stored_37450, _frontier_nnz_37453, _frontier_use_dense_37451, _frontier_to_sparse_37452, _frontier_stored_37454, _remaining_in_alt_37443
    glam_args = (G, )
    _init_arg_37432 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_37432, G, ) = kernel_125833d6e84042b39259c4d6c770e309(G, _init_arg_37432)
    decomp = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, fill(Int64(0), Int(_init_arg_37432[]))), Int(_init_arg_37432[])))
    _init_arg_37432 = glam_release!(_init_arg_37432, glam_args)
    degree = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 0), ))
    remaining = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(G, 0), ))
    remaining_count = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    k = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _condition_37434 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
    (_condition_37434, G, decomp, degree, k, remaining, remaining_count, ) = kernel_05c3d9f294274d4eb10bcb0a99d3c42d(G, decomp, degree, remaining, remaining_count, k, _condition_37434, finch_size(G, 0), finch_size(G, 1), finch_size(degree, 0), finch_size(remaining, 0))
    while _condition_37434[]
        _condition_37434 = glam_release!(_condition_37434, glam_args)
        frontier = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(degree, 0), ))
        frontier_count = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        _condition_37435 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _init_arg_37437 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (_condition_37435, _init_arg_37437, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, ) = kernel_d5832bb6c5204e4aa2944d5137200cb7(k, degree, remaining, decomp, G, remaining_count, frontier, frontier_count, _condition_37435, _init_arg_37437, finch_size(degree, 0), finch_size(remaining, 0), finch_size(frontier, 0))
        _remaining_alt_37436 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_37437[]))), Int(_init_arg_37437[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_37437[])), Finch.PlusOneVector(Int64[])))
        _init_arg_37437 = glam_release!(_init_arg_37437, glam_args)
        _remaining_in_dense_37438 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _init_arg_37445 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (_condition_37435, _init_arg_37445, _remaining_alt_37436, _remaining_in_dense_37438, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, ) = kernel_d89350286c574ffaae20c208aac69f6c(frontier, _condition_37435, _remaining_alt_37436, G, decomp, degree, frontier_count, k, remaining, remaining_count, _remaining_in_dense_37438, _init_arg_37445)
        _frontier_alt_37444 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_37445[]))), Int(_init_arg_37445[])))
        _init_arg_37445 = glam_release!(_init_arg_37445, glam_args)
        _frontier_in_dense_37446 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (_condition_37435, _frontier_alt_37444, _frontier_in_dense_37446, _remaining_alt_37436, _remaining_in_dense_37438, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, ) = kernel_0d43db3db612458384017950fe9fc370(_condition_37435, _frontier_alt_37444, _remaining_alt_37436, _remaining_in_dense_37438, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, _frontier_in_dense_37446)
        while _condition_37435[]
            _condition_37435 = glam_release!(_condition_37435, glam_args)
            _remaining_count_37426 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(remaining, 0), ))
            _degree_37427 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(remaining, 0), ))
            _condition_37435 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            glam_release!(degree, glam_args)
            glam_release!(remaining_count, glam_args)
            (_condition_37435, _frontier_alt_37444, _frontier_in_dense_37446, _remaining_alt_37436, _remaining_in_dense_37438, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, ) = kernel_30cca31e93e44c4f94aa98abe247a161(remaining_count, frontier_count, remaining, frontier, G, degree, k, _frontier_alt_37444, _frontier_in_dense_37446, _remaining_alt_37436, _remaining_in_dense_37438, decomp, _remaining_count_37426, delta, _degree_37427, _condition_37435, finch_size(remaining, 0), finch_size(frontier, 0), finch_size(G, 1))
            delta = glam_release!(delta, glam_args)
            while _condition_37435[]
                _condition_37435 = glam_release!(_condition_37435, glam_args)
                _remaining_count_37426 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                glam_release!(remaining_count, glam_args)
                (_frontier_alt_37444, _frontier_in_dense_37446, _remaining_alt_37436, _remaining_in_dense_37438, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_3949dd9180134e8fbef6d7248e7a8e25(remaining_count, frontier_count, _frontier_alt_37444, _frontier_in_dense_37446, _remaining_alt_37436, _remaining_in_dense_37438, G, decomp, degree, frontier, k, remaining, _remaining_count_37426)
                frontier_count = glam_release!(frontier_count, glam_args)
                if _frontier_in_dense_37446[]
                    if _remaining_in_dense_37438[]
                        _remaining_in_dense_37438 = glam_release!(_remaining_in_dense_37438, glam_args)
                        _remaining_nnz_37441 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _remaining_use_dense_37439 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _remaining_to_sparse_37440 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (_frontier_alt_37444, _frontier_in_dense_37446, _remaining_alt_37436, _remaining_to_sparse_37440, _remaining_use_dense_37439, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_9da602c9a8d344d7a3cabb3177bcef5c(remaining, _frontier_alt_37444, _frontier_in_dense_37446, _remaining_alt_37436, G, decomp, degree, frontier, k, remaining_count, _remaining_nnz_37441, _remaining_use_dense_37439, _remaining_to_sparse_37440, finch_size(remaining, 0), finch_size(_frontier_alt_37444, 0))
                        _remaining_nnz_37441 = glam_release!(_remaining_nnz_37441, glam_args)
                        if _remaining_to_sparse_37440[]
                            _remaining_to_sparse_37440 = glam_release!(_remaining_to_sparse_37440, glam_args)
                            _remaining_alt_37436 = glam_release!(_remaining_alt_37436, glam_args)
                            _remaining_alt_37436 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(remaining, 0), ))
                            (_frontier_alt_37444, _frontier_in_dense_37446, _remaining_alt_37436, _remaining_use_dense_37439, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_47f469f14c654969a14d2d44ef1fe721(remaining, _frontier_alt_37444, _frontier_in_dense_37446, _remaining_use_dense_37439, G, decomp, degree, frontier, k, remaining_count, _remaining_alt_37436, finch_size(remaining, 0))
                        else
                            _remaining_to_sparse_37440 = glam_release!(_remaining_to_sparse_37440, glam_args)
                        end
                    else
                        _remaining_in_dense_37438 = glam_release!(_remaining_in_dense_37438, glam_args)
                        (_frontier_alt_37444, _frontier_in_dense_37446, _remaining_alt_37436, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_80c783e8d06c4704be4670387b125454(_remaining_alt_37436, _frontier_alt_37444, _frontier_in_dense_37446, G, decomp, degree, frontier, k, remaining, remaining_count, finch_size(_frontier_alt_37444, 0))
                        _remaining_stored_37442 = glam_dimension_size(_remaining_alt_37436, 0)
                        _remaining_use_dense_37439 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (_frontier_alt_37444, _frontier_in_dense_37446, _remaining_alt_37436, _remaining_use_dense_37439, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_0be316d93cc8487a9448a69811868ee6(_remaining_stored_37442, _remaining_alt_37436, _frontier_alt_37444, _frontier_in_dense_37446, G, decomp, degree, frontier, k, remaining, remaining_count, _remaining_use_dense_37439)
                        _remaining_stored_37442 = glam_release!(_remaining_stored_37442, glam_args)
                        if _remaining_use_dense_37439[]
                            remaining = glam_release!(remaining, glam_args)
                            remaining = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_remaining_alt_37436, 0), ))
                            (_frontier_alt_37444, _frontier_in_dense_37446, _remaining_alt_37436, _remaining_use_dense_37439, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_1a760d17360f4e3392fa894c749575bc(_remaining_alt_37436, _frontier_alt_37444, _frontier_in_dense_37446, _remaining_use_dense_37439, G, decomp, degree, frontier, k, remaining_count, remaining, finch_size(_remaining_alt_37436, 0))
                        end
                    end
                else
                    if _remaining_in_dense_37438[]
                        _remaining_in_dense_37438 = glam_release!(_remaining_in_dense_37438, glam_args)
                        _remaining_nnz_37441 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _remaining_use_dense_37439 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _remaining_to_sparse_37440 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (_frontier_alt_37444, _frontier_in_dense_37446, _remaining_alt_37436, _remaining_to_sparse_37440, _remaining_use_dense_37439, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_2f58f1ee7a83440980b6d5d54896bad5(remaining, frontier, _frontier_alt_37444, _frontier_in_dense_37446, _remaining_alt_37436, G, decomp, degree, k, remaining_count, _remaining_nnz_37441, _remaining_use_dense_37439, _remaining_to_sparse_37440, finch_size(remaining, 0), finch_size(frontier, 0))
                        _remaining_nnz_37441 = glam_release!(_remaining_nnz_37441, glam_args)
                        if _remaining_to_sparse_37440[]
                            _remaining_to_sparse_37440 = glam_release!(_remaining_to_sparse_37440, glam_args)
                            _remaining_alt_37436 = glam_release!(_remaining_alt_37436, glam_args)
                            _remaining_alt_37436 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(remaining, 0), ))
                            (_frontier_alt_37444, _frontier_in_dense_37446, _remaining_alt_37436, _remaining_use_dense_37439, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_47f469f14c654969a14d2d44ef1fe721(remaining, _frontier_alt_37444, _frontier_in_dense_37446, _remaining_use_dense_37439, G, decomp, degree, frontier, k, remaining_count, _remaining_alt_37436, finch_size(remaining, 0))
                        else
                            _remaining_to_sparse_37440 = glam_release!(_remaining_to_sparse_37440, glam_args)
                        end
                    else
                        _remaining_in_dense_37438 = glam_release!(_remaining_in_dense_37438, glam_args)
                        (_frontier_alt_37444, _frontier_in_dense_37446, _remaining_alt_37436, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_8fec105cb8ff4d9dabd2666784379969(_remaining_alt_37436, frontier, _frontier_alt_37444, _frontier_in_dense_37446, G, decomp, degree, k, remaining, remaining_count, finch_size(frontier, 0))
                        _remaining_stored_37442 = glam_dimension_size(_remaining_alt_37436, 0)
                        _remaining_use_dense_37439 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (_frontier_alt_37444, _frontier_in_dense_37446, _remaining_alt_37436, _remaining_use_dense_37439, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_0be316d93cc8487a9448a69811868ee6(_remaining_stored_37442, _remaining_alt_37436, _frontier_alt_37444, _frontier_in_dense_37446, G, decomp, degree, frontier, k, remaining, remaining_count, _remaining_use_dense_37439)
                        _remaining_stored_37442 = glam_release!(_remaining_stored_37442, glam_args)
                        if _remaining_use_dense_37439[]
                            remaining = glam_release!(remaining, glam_args)
                            remaining = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_remaining_alt_37436, 0), ))
                            (_frontier_alt_37444, _frontier_in_dense_37446, _remaining_alt_37436, _remaining_use_dense_37439, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_1a760d17360f4e3392fa894c749575bc(_remaining_alt_37436, _frontier_alt_37444, _frontier_in_dense_37446, _remaining_use_dense_37439, G, decomp, degree, frontier, k, remaining_count, remaining, finch_size(_remaining_alt_37436, 0))
                        end
                    end
                end
                _remaining_in_dense_37438 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (_frontier_alt_37444, _frontier_in_dense_37446, _remaining_alt_37436, _remaining_in_dense_37438, _remaining_use_dense_37439, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_6ddc3d63fb51406db99dc9b22d5a285c(_remaining_use_dense_37439, _frontier_alt_37444, _frontier_in_dense_37446, _remaining_alt_37436, G, decomp, degree, frontier, k, remaining, remaining_count, _remaining_in_dense_37438)
                if _remaining_use_dense_37439[]
                    _remaining_use_dense_37439 = glam_release!(_remaining_use_dense_37439, glam_args)
                    if _frontier_in_dense_37446[]
                        delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
                        (_frontier_alt_37444, _frontier_in_dense_37446, _remaining_alt_37436, _remaining_in_dense_37438, G, decomp, degree, delta, frontier, k, remaining, remaining_count, ) = kernel_e8aa20d75bda4ab4a58c2dac99346ab9(_frontier_alt_37444, G, remaining, _frontier_in_dense_37446, _remaining_alt_37436, _remaining_in_dense_37438, decomp, degree, frontier, k, remaining_count, delta, finch_size(_frontier_alt_37444, 0), finch_size(G, 1))
                    else
                        delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
                        (_frontier_alt_37444, _frontier_in_dense_37446, _remaining_alt_37436, _remaining_in_dense_37438, G, decomp, degree, delta, frontier, k, remaining, remaining_count, ) = kernel_fa9633ae294241b2a71b7e91a922e1c4(frontier, G, remaining, _frontier_alt_37444, _frontier_in_dense_37446, _remaining_alt_37436, _remaining_in_dense_37438, decomp, degree, k, remaining_count, delta, finch_size(frontier, 0), finch_size(G, 1))
                    end
                    _degree_37427 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(remaining, 0), ))
                    (_degree_37427, _frontier_alt_37444, _frontier_in_dense_37446, _remaining_alt_37436, _remaining_in_dense_37438, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_828ba2a3e9c644e89be2c1468f026f59(remaining, degree, delta, _frontier_alt_37444, _frontier_in_dense_37446, _remaining_alt_37436, _remaining_in_dense_37438, G, decomp, frontier, k, remaining_count, _degree_37427, finch_size(remaining, 0), finch_size(_degree_37427, 0))
                    delta = glam_release!(delta, glam_args)
                    if _frontier_in_dense_37446[]
                        _frontier_in_dense_37446 = glam_release!(_frontier_in_dense_37446, glam_args)
                        _frontier_alt_37444 = glam_release!(_frontier_alt_37444, glam_args)
                        _frontier_alt_37444 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(remaining, 0), ))
                        _frontier_nnz_37449 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _frontier_use_dense_37447 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _frontier_to_sparse_37448 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (_frontier_alt_37444, _frontier_to_sparse_37448, _frontier_use_dense_37447, _remaining_alt_37436, _remaining_in_dense_37438, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_21c6fbbf590d4546b34412ccbfa8996a(remaining, _degree_37427, k, _remaining_alt_37436, _remaining_in_dense_37438, G, decomp, degree, frontier, remaining_count, _frontier_alt_37444, _frontier_nnz_37449, _frontier_use_dense_37447, _frontier_to_sparse_37448, finch_size(remaining, 0), finch_size(_frontier_alt_37444, 0))
                        _degree_37427 = glam_release!(_degree_37427, glam_args)
                        _frontier_nnz_37449 = glam_release!(_frontier_nnz_37449, glam_args)
                        if _frontier_to_sparse_37448[]
                            _frontier_to_sparse_37448 = glam_release!(_frontier_to_sparse_37448, glam_args)
                            frontier = glam_release!(frontier, glam_args)
                            frontier = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_frontier_alt_37444, 0), ))
                            (_frontier_alt_37444, _frontier_use_dense_37447, _remaining_alt_37436, _remaining_in_dense_37438, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_2e4d0d5272df4069a00ca539c86a8380(_frontier_alt_37444, _frontier_use_dense_37447, _remaining_alt_37436, _remaining_in_dense_37438, G, decomp, degree, k, remaining, remaining_count, frontier, finch_size(_frontier_alt_37444, 0))
                        else
                            _frontier_to_sparse_37448 = glam_release!(_frontier_to_sparse_37448, glam_args)
                        end
                    else
                        _frontier_in_dense_37446 = glam_release!(_frontier_in_dense_37446, glam_args)
                        frontier = glam_release!(frontier, glam_args)
                        frontier = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(remaining, 0), ))
                        (_frontier_alt_37444, _remaining_alt_37436, _remaining_in_dense_37438, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_1d0510289dfb43e3ac60b8ffa65d1e0d(remaining, _degree_37427, k, _frontier_alt_37444, _remaining_alt_37436, _remaining_in_dense_37438, G, decomp, degree, remaining_count, frontier, finch_size(remaining, 0))
                        _degree_37427 = glam_release!(_degree_37427, glam_args)
                        _frontier_stored_37450 = glam_dimension_size(frontier, 0)
                        _frontier_use_dense_37447 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (_frontier_alt_37444, _frontier_use_dense_37447, _remaining_alt_37436, _remaining_in_dense_37438, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_8c38087cc29941e3b65d1c8dea7f094a(_frontier_stored_37450, frontier, _frontier_alt_37444, _remaining_alt_37436, _remaining_in_dense_37438, G, decomp, degree, k, remaining, remaining_count, _frontier_use_dense_37447)
                        _frontier_stored_37450 = glam_release!(_frontier_stored_37450, glam_args)
                        if _frontier_use_dense_37447[]
                            _frontier_alt_37444 = glam_release!(_frontier_alt_37444, glam_args)
                            _frontier_alt_37444 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(frontier, 0), ))
                            (_frontier_alt_37444, _frontier_use_dense_37447, _remaining_alt_37436, _remaining_in_dense_37438, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_7bb52c3f16fb482d91514122a5bb1d93(frontier, _frontier_use_dense_37447, _remaining_alt_37436, _remaining_in_dense_37438, G, decomp, degree, k, remaining, remaining_count, _frontier_alt_37444, finch_size(frontier, 0))
                        end
                    end
                    _frontier_in_dense_37446 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (_frontier_alt_37444, _frontier_in_dense_37446, _remaining_alt_37436, _remaining_in_dense_37438, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_1d92c5c6dcf5422ebcd0d10979e7b5d6(_frontier_use_dense_37447, _frontier_alt_37444, _remaining_alt_37436, _remaining_in_dense_37438, G, decomp, degree, frontier, k, remaining, remaining_count, _frontier_in_dense_37446)
                    _frontier_use_dense_37447 = glam_release!(_frontier_use_dense_37447, glam_args)
                else
                    _remaining_use_dense_37439 = glam_release!(_remaining_use_dense_37439, glam_args)
                    if _frontier_in_dense_37446[]
                        delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
                        (_frontier_alt_37444, _frontier_in_dense_37446, _remaining_alt_37436, _remaining_in_dense_37438, G, decomp, degree, delta, frontier, k, remaining, remaining_count, ) = kernel_5538dc9b7d6541b5b9be61797f84a3d6(_frontier_alt_37444, G, _remaining_alt_37436, _frontier_in_dense_37446, _remaining_in_dense_37438, decomp, degree, frontier, k, remaining, remaining_count, delta, finch_size(_frontier_alt_37444, 0), finch_size(G, 1))
                    else
                        delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
                        (_frontier_alt_37444, _frontier_in_dense_37446, _remaining_alt_37436, _remaining_in_dense_37438, G, decomp, degree, delta, frontier, k, remaining, remaining_count, ) = kernel_de15ce48e964442380972b0fcebe19dd(frontier, G, _remaining_alt_37436, _frontier_alt_37444, _frontier_in_dense_37446, _remaining_in_dense_37438, decomp, degree, k, remaining, remaining_count, delta, finch_size(frontier, 0), finch_size(G, 1))
                    end
                    _degree_37427 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_remaining_alt_37436, 0), ))
                    (_degree_37427, _frontier_alt_37444, _frontier_in_dense_37446, _remaining_alt_37436, _remaining_in_dense_37438, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_cc58003e89f34795a3714d19b9fba4dc(_remaining_alt_37436, degree, delta, _frontier_alt_37444, _frontier_in_dense_37446, _remaining_in_dense_37438, G, decomp, frontier, k, remaining, remaining_count, _degree_37427, finch_size(_remaining_alt_37436, 0), finch_size(_degree_37427, 0))
                    delta = glam_release!(delta, glam_args)
                    if _frontier_in_dense_37446[]
                        _frontier_in_dense_37446 = glam_release!(_frontier_in_dense_37446, glam_args)
                        _frontier_alt_37444 = glam_release!(_frontier_alt_37444, glam_args)
                        _frontier_alt_37444 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_remaining_alt_37436, 0), ))
                        _frontier_nnz_37453 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _frontier_use_dense_37451 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _frontier_to_sparse_37452 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (_frontier_alt_37444, _frontier_to_sparse_37452, _frontier_use_dense_37451, _remaining_alt_37436, _remaining_in_dense_37438, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_7bf56dbe2ac54549985478268ac6b3d2(_remaining_alt_37436, _degree_37427, k, _remaining_in_dense_37438, G, decomp, degree, frontier, remaining, remaining_count, _frontier_alt_37444, _frontier_nnz_37453, _frontier_use_dense_37451, _frontier_to_sparse_37452, finch_size(_remaining_alt_37436, 0), finch_size(_frontier_alt_37444, 0))
                        _degree_37427 = glam_release!(_degree_37427, glam_args)
                        _frontier_nnz_37453 = glam_release!(_frontier_nnz_37453, glam_args)
                        if _frontier_to_sparse_37452[]
                            _frontier_to_sparse_37452 = glam_release!(_frontier_to_sparse_37452, glam_args)
                            frontier = glam_release!(frontier, glam_args)
                            frontier = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_frontier_alt_37444, 0), ))
                            (_frontier_alt_37444, _frontier_use_dense_37451, _remaining_alt_37436, _remaining_in_dense_37438, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_2e4d0d5272df4069a00ca539c86a8380(_frontier_alt_37444, _frontier_use_dense_37451, _remaining_alt_37436, _remaining_in_dense_37438, G, decomp, degree, k, remaining, remaining_count, frontier, finch_size(_frontier_alt_37444, 0))
                        else
                            _frontier_to_sparse_37452 = glam_release!(_frontier_to_sparse_37452, glam_args)
                        end
                    else
                        _frontier_in_dense_37446 = glam_release!(_frontier_in_dense_37446, glam_args)
                        frontier = glam_release!(frontier, glam_args)
                        frontier = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_remaining_alt_37436, 0), ))
                        (_frontier_alt_37444, _remaining_alt_37436, _remaining_in_dense_37438, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_e402e6ea89d242869e05f3f6cfec75d0(_remaining_alt_37436, _degree_37427, k, _frontier_alt_37444, _remaining_in_dense_37438, G, decomp, degree, remaining, remaining_count, frontier, finch_size(_remaining_alt_37436, 0))
                        _degree_37427 = glam_release!(_degree_37427, glam_args)
                        _frontier_stored_37454 = glam_dimension_size(frontier, 0)
                        _frontier_use_dense_37451 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (_frontier_alt_37444, _frontier_use_dense_37451, _remaining_alt_37436, _remaining_in_dense_37438, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_8c38087cc29941e3b65d1c8dea7f094a(_frontier_stored_37454, frontier, _frontier_alt_37444, _remaining_alt_37436, _remaining_in_dense_37438, G, decomp, degree, k, remaining, remaining_count, _frontier_use_dense_37451)
                        _frontier_stored_37454 = glam_release!(_frontier_stored_37454, glam_args)
                        if _frontier_use_dense_37451[]
                            _frontier_alt_37444 = glam_release!(_frontier_alt_37444, glam_args)
                            _frontier_alt_37444 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(frontier, 0), ))
                            (_frontier_alt_37444, _frontier_use_dense_37451, _remaining_alt_37436, _remaining_in_dense_37438, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_7bb52c3f16fb482d91514122a5bb1d93(frontier, _frontier_use_dense_37451, _remaining_alt_37436, _remaining_in_dense_37438, G, decomp, degree, k, remaining, remaining_count, _frontier_alt_37444, finch_size(frontier, 0))
                        end
                    end
                    _frontier_in_dense_37446 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (_frontier_alt_37444, _frontier_in_dense_37446, _remaining_alt_37436, _remaining_in_dense_37438, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_1d92c5c6dcf5422ebcd0d10979e7b5d6(_frontier_use_dense_37451, _frontier_alt_37444, _remaining_alt_37436, _remaining_in_dense_37438, G, decomp, degree, frontier, k, remaining, remaining_count, _frontier_in_dense_37446)
                    _frontier_use_dense_37451 = glam_release!(_frontier_use_dense_37451, glam_args)
                end
                if _frontier_in_dense_37446[]
                    frontier_count = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (_frontier_alt_37444, _frontier_in_dense_37446, _remaining_alt_37436, _remaining_in_dense_37438, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, ) = kernel_341055db4d014cacb17871c20906dffe(_frontier_alt_37444, _frontier_in_dense_37446, _remaining_alt_37436, _remaining_in_dense_37438, G, decomp, degree, frontier, k, remaining, remaining_count, frontier_count, finch_size(_frontier_alt_37444, 0))
                else
                    frontier_count = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (_frontier_alt_37444, _frontier_in_dense_37446, _remaining_alt_37436, _remaining_in_dense_37438, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, ) = kernel_9234aabd02874638a3935333a87e51b1(frontier, _frontier_alt_37444, _frontier_in_dense_37446, _remaining_alt_37436, _remaining_in_dense_37438, G, decomp, degree, k, remaining, remaining_count, frontier_count, finch_size(frontier, 0))
                end
                _condition_37435 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (_condition_37435, _frontier_alt_37444, _frontier_in_dense_37446, _remaining_alt_37436, _remaining_in_dense_37438, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, ) = kernel_1557cd853aaf4803a9b43aa6431d3cbd(frontier_count, _frontier_alt_37444, _frontier_in_dense_37446, _remaining_alt_37436, _remaining_in_dense_37438, G, decomp, degree, frontier, k, remaining, remaining_count, _condition_37435)
            end
            _condition_37435 = glam_release!(_condition_37435, glam_args)
            break
        end
        _condition_37435 = glam_release!(_condition_37435, glam_args)
        _remaining_in_alt_37443 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (_frontier_in_dense_37446, _remaining_alt_37436, _remaining_in_alt_37443, G, decomp, degree, k, remaining, remaining_count, ) = kernel_8b10da50d048450cb0911eab3c28e21f(_remaining_in_dense_37438, _frontier_in_dense_37446, _remaining_alt_37436, G, decomp, degree, k, remaining, remaining_count, _remaining_in_alt_37443)
        _frontier_alt_37444 = glam_release!(_frontier_alt_37444, glam_args)
        _remaining_in_dense_37438 = glam_release!(_remaining_in_dense_37438, glam_args)
        frontier = glam_release!(frontier, glam_args)
        frontier_count = glam_release!(frontier_count, glam_args)
        if _remaining_in_alt_37443[]
            _remaining_in_alt_37443 = glam_release!(_remaining_in_alt_37443, glam_args)
            remaining = glam_release!(remaining, glam_args)
            remaining = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_remaining_alt_37436, 0), ))
            (_frontier_in_dense_37446, G, decomp, degree, k, remaining, remaining_count, ) = kernel_8fb50f48b075482e93e28663d4714246(_remaining_alt_37436, _frontier_in_dense_37446, G, decomp, degree, k, remaining_count, remaining, finch_size(_remaining_alt_37436, 0))
            _remaining_alt_37436 = glam_release!(_remaining_alt_37436, glam_args)
        else
            _remaining_in_alt_37443 = glam_release!(_remaining_in_alt_37443, glam_args)
            _remaining_alt_37436 = glam_release!(_remaining_alt_37436, glam_args)
        end
        if _frontier_in_dense_37446[]
            _frontier_in_dense_37446 = glam_release!(_frontier_in_dense_37446, glam_args)
        else
            _frontier_in_dense_37446 = glam_release!(_frontier_in_dense_37446, glam_args)
        end
        _condition_37434 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (_condition_37434, G, decomp, degree, k, remaining, remaining_count, ) = kernel_a1de7a245849463ab29a0a5103213a9f(remaining_count, G, decomp, degree, k, remaining, _condition_37434)
    end
    _condition_37434 = glam_release!(_condition_37434, glam_args)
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
